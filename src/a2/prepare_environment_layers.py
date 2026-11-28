"""Prepare native DEM slope and a topological HydroRIVERS grid from public inputs."""

import argparse
import json
from math import ceil, floor
from pathlib import Path
from tempfile import TemporaryDirectory
import zipfile

import numpy as np
from pyproj import Geod, Transformer
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from scipy.ndimage import distance_transform_edt
import shapefile
from shapely.geometry import shape
from shapely.ops import transform as transform_shape

from run_validation_ablation import digest, read_csv


NETWORK_NAMES = ("nearest_mapped_river_m", "nearest_reach_upstream_area_km2",
                 "downstream_km_to_strahler_5")


def write_tif(path, values, crs, transform, names):
    with rasterio.open(path, "w", driver="GTiff", height=values.shape[1], width=values.shape[2],
                       count=values.shape[0], dtype="float32", crs=crs, transform=transform,
                       nodata=np.nan, compress="deflate", predictor=3, tiled=True) as out:
        out.write(values.astype("float32", copy=False))
        out.descriptions = names


def slope_file(dem, output):
    with rasterio.open(dem) as src:
        if src.crs.to_epsg() != 4326 or src.transform.b or src.transform.d:
            raise ValueError(f"Unexpected DEM grid: {dem}")
        z = src.read(1, masked=True).astype("float32").filled(np.nan)
        lat = src.transform.f + (np.arange(src.height) + .5) * src.transform.e
        lon = np.full_like(lat, src.transform.c)
        geod = Geod(ellps="WGS84")
        _, _, dx = geod.inv(lon, lat, lon + src.transform.a, lat)
        _, _, dy = geod.inv(lon, lat, lon, lat + src.transform.e)
        dr, dc = np.gradient(z)
        slope = np.rad2deg(np.arctan(np.hypot(dr / dy[:, None], dc / dx[:, None])))
        write_tif(output, slope[None], src.crs, src.transform, ("slope_deg",))


def padded_region(bounds, gap):
    return (bounds[0] - gap, bounds[1] - gap, bounds[2] + gap, bounds[3] + gap)


def route_lengths(graph, local_ids):
    memo = {}
    for start in local_ids:
        path, seen = [], set()
        here = start
        while here in graph and here not in memo and here not in seen:
            follows, distance, order = graph[here]
            if order >= 5:
                memo[here] = 0.0
                break
            seen.add(here)
            path.append((here, distance))
            here = follows
        distance = memo.get(here, np.nan)
        for rid, reach_km in reversed(path):
            distance += reach_km
            memo[rid] = distance
    return memo


def network_grid(reader, graph, bounds, epsg, output):
    region = padded_region(bounds, .35)
    transform = Transformer.from_crs(4326, epsg, always_xy=True)
    left, bottom, right, top = transform.transform_bounds(*region, densify_pts=21)
    step = 90
    left, bottom = floor(left / step) * step, floor(bottom / step) * step
    right, top = ceil(right / step) * step, ceil(top / step) * step
    affine = from_origin(left, top, step, step)
    size = (round((top - bottom) / step), round((right - left) / step))
    features, ids, areas = [], [], []
    fields = ["HYRIV_ID", "UPLAND_SKM"]
    for record in reader.iterShapeRecords(bbox=region, fields=fields):
        geometry = transform_shape(transform.transform, shape(record.shape.__geo_interface__))
        if geometry.is_empty:
            continue
        ids.append(int(record.record["HYRIV_ID"]))
        areas.append(float(record.record["UPLAND_SKM"]))
        features.append((geometry, len(ids)))
    if not features:
        raise ValueError("No usable HydroRIVERS reaches in raster area")
    reaches = rasterize(features, out_shape=size, transform=affine, dtype="int32", all_touched=True)
    lengths = route_lengths(graph, ids)
    distance, nearest = distance_transform_edt(reaches == 0, sampling=step, return_indices=True)
    index = reaches[tuple(nearest)]
    upstream = np.asarray([np.nan, *areas], dtype="float32")[index]
    flow_distance = np.asarray([np.nan, *(lengths.get(r, np.nan) for r in ids)], dtype="float32")[index]
    write_tif(output, np.stack((distance.astype("float32"), upstream, flow_distance)),
              f"EPSG:{epsg}", affine, NETWORK_NAMES)
    return {"bbox_with_buffer": region, "crs": epsg, "grid_m": step, "reach_count": len(ids),
            "reaches_linked_to_order_5": int(np.isfinite([lengths.get(r, np.nan) for r in ids]).sum()),
            "raster": str(output), "sha256": digest(output)}


def run(raw, manifest, split, hengzhou, output):
    inventory = json.loads((raw / "validated_inventory.json").read_bytes())
    for entry in inventory:
        p = raw / entry["name"]
        if p.stat().st_size != entry["bytes"] or digest(p) != entry["sha256"]:
            raise ValueError(f"Asset integrity check failed: {p}")
    split_ids = {r["sample_id"] for r in read_csv(split) if r["split"] in ("train", "val")}
    bounds = np.array([json.loads(r["bounds"]) for r in read_csv(manifest) if r["sample_id"] in split_ids])
    extent = [bounds[:, 0].min(), bounds[:, 1].min(), bounds[:, 2].max(), bounds[:, 3].max()]
    output.mkdir(parents=True, exist_ok=False)
    slopes = []
    for p in sorted(raw.glob("*_DEM.tif")):
        dest = output / p.name.replace("_DEM.tif", "_SLOPE.tif")
        slope_file(p, dest)
        slopes.append({"file": str(dest), "source": str(p), "sha256": digest(dest)})
    bounds_heng = json.loads(hengzhou.read_bytes())["reservoir_search_bbox"]
    zones = {}
    with TemporaryDirectory(dir=output) as scratch, zipfile.ZipFile(raw / "HydroRIVERS_v10_as_shp.zip") as archive:
        members = {}
        for member in archive.namelist():
            file = Path(member)
            if file.suffix in (".shp", ".shx", ".dbf") and file.stem.lower().endswith("_as"):
                path = Path(scratch) / file.name
                with path.open("wb") as dst, archive.open(member) as src:
                    while chunk := src.read(4 * 1024 * 1024):
                        dst.write(chunk)
                members[file.suffix] = path
        if set(members) != {".shp", ".shx", ".dbf"}:
            raise ValueError(f"HydroRIVERS shapefile members unavailable: {members.keys()}")
        with shapefile.Reader(str(members[".shp"])) as reader:
            graph = {int(r["HYRIV_ID"]): (int(r["NEXT_DOWN"]), float(r["LENGTH_KM"]), int(r["ORD_STRA"]))
                     for r in reader.iterRecords(fields=["HYRIV_ID", "NEXT_DOWN", "LENGTH_KM", "ORD_STRA"])}
            for name, bbox, epsg in (("attachment", extent, 32650), ("hengzhou", bounds_heng, 32649)):
                zones[name] = network_grid(reader, graph, bbox, epsg, output / f"{name}_network.tif")
    (output / "complete.json").write_text(json.dumps({
        "status": "COMPLETE", "raw_inventory_sha256": digest(raw / "validated_inventory.json"), "slopes": slopes,
        "graph_reaches_in_source": len(graph), "networks": zones, "code_sha256": digest(Path(__file__)),
        "nearest_reach_assignment": "Nearest rasterized segment in 90 m UTM grid; approximate geographic association",
        "network_distance": "Following HydroRIVERS NEXT_DOWN, sum length before first Strahler order >= 5",
    }, indent=2))
    print("Prepared slopes and network grids", {name: data["reach_count"] for name, data in zones.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "manifest", "split", "hengzhou", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    run(a.raw, a.manifest, a.split, a.hengzhou, a.output)
