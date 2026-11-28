"""Replay the archived A3 radar rules on a larger, grid-aligned footprint."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

from affine import Affine
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.warp import transform_bounds, transform_geom
from scipy.ndimage import binary_erosion, median_filter

from compute_a3_water_balance import balance, inspect_snap_bands, radar, warp
from prepare_a3_airsat_grid import align
from prepare_a3_hengzhou_grid import read_sar


EXTENT = (109.17, 22.86, 109.38, 23.04)
CORE_EXTENT = (109.22, 22.88, 109.30, 22.99)
CASES = ("strict", "central", "broad")


def footprint(bounds, profile):
    west, south, east, north = bounds
    corners = [[west, south], [east, south], [east, north], [west, north], [west, south]]
    shape = transform_geom("EPSG:4326", profile["crs"], {"type": "Polygon", "coordinates": [corners]})
    return geometry_mask([shape], (profile["height"], profile["width"]), profile["transform"], invert=True)


def expanded_grid(core):
    with rasterio.open(core) as ds:
        profile = ds.profile.copy()
        transform = ds.transform
        assert ds.crs.to_epsg() == 32649 and transform.a == 10 and transform.e == -10
        west, south, east, north = transform_bounds("EPSG:4326", ds.crs, *EXTENT)
        col0, row0 = np.floor(~transform * (west, north)).astype(int)
        col1, row1 = np.ceil(~transform * (east, south)).astype(int)
        original = np.s_[-row0:ds.height-row0, -col0:ds.width-col0]
        profile.update(transform=transform * Affine.translation(int(col0), int(row0)),
                       width=int(col1-col0), height=int(row1-row0))
    return profile, original


def earlier_layers(core, calibration, s1d, snap_bands, dem, destination):
    profile, _ = expanded_grid(core)
    thresholds = json.loads(calibration.read_bytes())["scenarios"]
    first, valid04 = radar(s1d, profile, inspect_snap_bands(snap_bands))
    elevation = warp(dem, profile, src_nodata=-9999)
    dy, dx = np.gradient(elevation, 10, 10)
    terrain = np.rad2deg(np.arctan(np.hypot(dx, dy))) <= 10
    layers = [valid04, terrain]
    for case in CASES:
        limits = thresholds[case]
        layers.append((first[0] < limits["s1d_vv_db"]) & (first[1] < limits["s1d_vh_db"]))
    inputs = {}
    for path in (core, calibration, s1d, snap_bands, dem):
        with path.open("rb") as stream:
            inputs[path.name] = file_digest(stream, "sha256").hexdigest()
    with rasterio.open(destination, "w", **{
        **profile, "count": len(layers), "dtype": "uint8", "nodata": None, "compress": "deflate"
    }) as ds:
        ds.write(np.stack(layers).astype("uint8"))
        ds.descriptions = ("valid04", "terrain", *CASES)
        ds.update_tags(source_sha256=json.dumps(inputs, sort_keys=True))


def run(core, core_grid, calibration, gf3b, airsat, earlier, output):
    thresholds = json.loads(calibration.read_bytes())["scenarios"]
    profile, original = expanded_grid(core)
    with rasterio.open(core) as ds:
        transform = ds.transform
        names = ("valid", "w0", "w1", "new", "receded")
        saved = {case: [ds.read(ds.descriptions.index(f"{case}_consensus_{name}")+1)
                        for name in names] for case in CASES}

    frame = footprint(EXTENT, profile)
    core_frame = np.zeros(frame.shape, dtype=bool)
    with rasterio.open(core_grid) as ds:
        assert ds.transform == transform and ds.crs == profile["crs"]
        core_frame[original] = ds.read(ds.descriptions.index("aoi")+1) == 1
    assert not np.any(core_frame & ~frame)
    with rasterio.open(earlier) as ds:
        assert ds.descriptions == ("valid04", "terrain", *CASES)
        assert (ds.crs, ds.transform, ds.height, ds.width) == tuple(
            profile[key] for key in ("crs", "transform", "height", "width"))
        valid04, terrain, *earlier_water = ds.read() == 1
        earlier_fingerprints = json.loads(ds.tags()["source_sha256"])
    event = [read_sar(gf3b, EXTENT, profile),
             align(airsat, profile, Resampling.average, 0, np.nan, "float32")]
    observed = [(np.isfinite(values) & (values > 0)) for values in event]
    both_event = binary_erosion(observed[0] & observed[1], structure=np.ones((3, 3)))
    filtered = [median_filter(np.log1p(np.maximum(np.nan_to_num(values), 0)), size=3)
                for values in event]
    outer = frame & ~core_frame
    valid_outer = outer & valid04 & both_event & terrain
    east = footprint((CORE_EXTENT[2], EXTENT[1], EXTENT[2], EXTENT[3]), profile) & outer
    if not np.any(valid_outer):
        raise ValueError("No additional common support in the expanded footprint")

    def area(mask):
        return int(np.count_nonzero(mask)) / 10000

    results = {}
    expanded = {}
    for case, early in zip(CASES, earlier_water, strict=True):
        limits = thresholds[case]
        cut = limits["event_log_dn_cutoffs"]
        late = (filtered[0] < cut["gf3b"]) & (filtered[1] < cut["airsat"])
        outside, _ = balance(valid_outer, early, late, .0001)
        valid_core = np.zeros(frame.shape, dtype=bool)
        valid_core[original] = saved[case][0] == 1
        if np.any(valid_core & ~core_frame):
            raise ValueError("Archived valid pixels extend outside the core boundary")
        expanded_valid = valid_core | valid_outer
        expanded_early = early & valid_outer
        expanded_early[original] |= saved[case][1] == 1
        expanded_late = late & valid_outer
        expanded_late[original] |= saved[case][2] == 1
        totals, layers = balance(expanded_valid, expanded_early, expanded_late, .0001)
        for name, layer in zip(names, layers, strict=True):
            expanded[f"{case}_{name}"] = np.where(expanded_valid, layer, 255).astype("uint8")
        results[case] = {
            "additional": outside, "extended": totals,
            "east_additional_new_km2": area(valid_outer & east & late & ~early),
            "cutoffs": limits["event_log_dn_cutoffs"],
        }

    for name, mask in {"domain": frame, "core_domain": core_frame, "gf3b_support": observed[0] & frame,
                       "airsat_support": observed[1] & frame, "july4_support": valid04 & frame}.items():
        expanded[name] = mask.astype("uint8")
    fingerprints = {}
    for path in (core, core_grid, calibration, gf3b, airsat, earlier):
        with path.open("rb") as stream:
            fingerprints[path.name] = file_digest(stream, "sha256").hexdigest()
    for name in (core.name, calibration.name):
        if earlier_fingerprints.pop(name) != fingerprints[name]:
            raise ValueError(f"Earlier-water archive was prepared against a different {name}")
    report = {
        "extent_wgs84": EXTENT, "core_extent_wgs84": CORE_EXTENT,
        "extent_km2": area(frame), "periphery_km2": area(outer),
        "periphery_support_km2": {
            "gf3b": area(outer & observed[0]), "airsat": area(outer & observed[1]),
            "both_event_radars": area(outer & both_event), "july4": area(outer & valid04),
            "all_filters": area(valid_outer), "east_of_original_box": area(valid_outer & east),
        },
        "scenarios": results, "sha256": fingerprints | earlier_fingerprints,
    }
    output.mkdir(exist_ok=False, parents=True)
    with rasterio.open(output/"expanded_masks.tif", "w", **{
        **profile, "count": len(expanded), "dtype": "uint8", "nodata": 255, "compress": "deflate"
    }) as ds:
        ds.write(np.stack(list(expanded.values())))
        ds.descriptions = tuple(expanded)
    (output/"coverage.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    earlier_parser = commands.add_parser("earlier")
    for key in ("core", "calibration", "s1d", "snap_bands", "dem", "destination"):
        earlier_parser.add_argument(key, type=Path)
    expanded_parser = commands.add_parser("replay")
    for key in ("core", "core_grid", "calibration", "gf3b", "airsat", "earlier", "output"):
        expanded_parser.add_argument(key, type=Path)
    options = vars(parser.parse_args())
    command = options.pop("command")
    (earlier_layers if command == "earlier" else run)(**options)
