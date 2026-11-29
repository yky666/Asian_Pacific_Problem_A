"""Check A3 against the cloud mask and the visible DP-15 overlay of Shan et al.

The map-panel check uses km-scale co-location of positive evidence. It cannot
measure omission or commission on the original DP-15 classification.
"""

import argparse
import hashlib
import json
from pathlib import Path

from affine import Affine
import numpy as np
from PIL import Image
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform


# Figure 5 is measured on a 1111 by 900 pixel rendition of the publisher image.
FIGURE_SIZE = (2550, 2066)
PREVIEW_SIZE = (1111, 900)
LONGITUDE_TICK = (678, 109 + 20 / 60)
LATITUDE_TICK = (245, 22 + 55 / 60)
SCALE_METRES_PER_PIXEL = 2000 / (1056 - 887)
ROAD_POINTS = (
    (60, 633), (150, 646), (245, 659), (330, 663), (420, 660), (490, 649),
    (570, 630), (650, 616), (750, 614), (850, 611), (950, 604), (1050, 596),
)
SHIFT_METRES = 200
SCENARIOS = ("strict", "central", "broad")
SCENE_ID = "S2B_49QCF_20260708_0_L2A"
FIGURE_URL = (
    "https://mdpi-res.com/remotesensing/remotesensing-18-04011/"
    "article_deploy/html/images/remotesensing-18-04011-g005.png"
)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def band(ds, name):
    return ds.read(ds.descriptions.index(name) + 1) == 1


def figure_grid():
    """Approximate geographic scale around the printed WGS84 ticks."""
    latitude = np.deg2rad(LATITUDE_TICK[1])
    a, e2 = 6378137, 0.00669437999014
    d = np.sqrt(1 - e2 * np.sin(latitude) ** 2)
    lon_per_pixel = SCALE_METRES_PER_PIXEL / (np.pi / 180 * a * np.cos(latitude) / d)
    lat_per_pixel = SCALE_METRES_PER_PIXEL / (np.pi / 180 * a * (1 - e2) / d**3)
    preview = Affine(
        lon_per_pixel, 0, LONGITUDE_TICK[1] - LONGITUDE_TICK[0] * lon_per_pixel,
        0, -lat_per_pixel, LATITUDE_TICK[1] + LATITUDE_TICK[0] * lat_per_pixel,
    )
    return preview, preview * Affine.scale(
        PREVIEW_SIZE[0] / FIGURE_SIZE[0], PREVIEW_SIZE[1] / FIGURE_SIZE[1]
    )


def check_road(preview, roads_path):
    """Check the published highway centreline without fitting the map to roads."""
    features = json.loads(roads_path.read_bytes())["features"]
    roads = [np.array(f["geometry"]["coordinates"]) for f in features
             if f["properties"]["highway"] == "motorway"]
    points = [preview * p for p in ROAD_POINTS]
    lon, lat = zip(*points)
    x, y = transform("EPSG:4326", "EPSG:32649", lon, lat)
    distances = []
    road_segments = []
    for road in roads:
        xs, ys = transform("EPSG:4326", "EPSG:32649", *road.T)
        coords = np.column_stack((xs, ys))
        road_segments.extend(zip(coords[:-1], coords[1:]))
    starts, ends = (np.stack(a) for a in zip(*road_segments))
    vectors = ends - starts
    lengths_squared = np.einsum("ij,ij->i", vectors, vectors)
    if np.any(lengths_squared <= 0):
        valid = lengths_squared > 0
        starts, vectors, lengths_squared = starts[valid], vectors[valid], lengths_squared[valid]
    for point in np.column_stack((x, y)):
        offsets = point - starts
        f = np.clip(np.einsum("ij,ij->i", offsets, vectors) / lengths_squared, 0, 1)
        distances.append(float(np.min(np.linalg.norm(offsets - f[:, None] * vectors, axis=1))))
    return {
        "sample_count": len(distances),
        "median_metres": round(float(np.median(distances)), 2),
        "maximum_metres": round(max(distances), 2),
        "distances_metres": [round(d, 2) for d in distances],
    }


def visible_dp15(path):
    with Image.open(path) as image:
        if image.size != FIGURE_SIZE:
            raise ValueError("Unexpected Figure 5 rendition")
        rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    red, green, blue = np.moveaxis(rgb, -1, 0)
    positive = (
        (red >= 215) & (green >= 185) &
        (red - green >= 20) & (red - green <= 30) &
        (green - blue >= 56) & (green - blue <= 71)
    )
    y, x = np.ogrid[:FIGURE_SIZE[1], :FIGURE_SIZE[0]]
    x = x * PREVIEW_SIZE[0] / FIGURE_SIZE[0]
    y = y * PREVIEW_SIZE[1] / FIGURE_SIZE[1]
    frame = (x >= 42) & (x <= 1097) & (y >= 50) & (y <= 844)
    furniture = ((x <= 788) & (y >= 763)) | ((x >= 872) & (y >= 789)) | (
        (x >= 1038) & (y <= 155)
    )
    return np.asarray(positive & frame & ~furniture, dtype=np.uint8)


def warp(values, src_transform, src_crs, ds, shift_x=0, shift_y=0):
    out = np.zeros(ds.shape, dtype=np.uint8)
    reproject(
        values, out, src_transform=src_transform, src_crs=src_crs,
        dst_transform=Affine.translation(-shift_x, -shift_y) * ds.transform,
        dst_crs=ds.crs, resampling=Resampling.nearest, dst_nodata=0,
    )
    return out


def grid_indices(ds):
    x = ds.transform.c + (np.arange(ds.width) + 0.5) * ds.transform.a
    y = ds.transform.f + (np.arange(ds.height) + 0.5) * ds.transform.e
    x = (x // 1000).astype(int)
    y = (y // 1000).astype(int)
    return (x - x.min())[None, :] + (y - y.min())[:, None] * (np.ptp(x) + 1)


def compare(figure, scl, masks, roads):
    preview, geographic = figure_grid()
    geolocation = check_road(preview, roads)
    if geolocation["maximum_metres"] > SHIFT_METRES:
        raise ValueError("Road agreement is insufficient for the stated figure placement check")

    positive = visible_dp15(figure)
    with rasterio.open(masks) as ds, rasterio.open(scl) as qa:
        if ds.crs.to_epsg() != 32649 or ds.res != (10, 10) or ds.transform.b or ds.transform.d:
            raise ValueError("Expected the archived north-up 10 m UTM grid")
        domain = band(ds, "domain")
        classes = warp(qa.read(1), qa.transform, qa.crs, ds)
        codes, counts = np.unique(classes[domain], return_counts=True)
        scl_counts = {str(int(code)): int(count) for code, count in zip(codes, counts)}

        valid = band(ds, "central_valid") & domain
        valid_by_scenario = [band(ds, name + "_valid") & domain for name in SCENARIOS]
        if any(not np.array_equal(item, valid) for item in valid_by_scenario):
            raise ValueError("Comparison uses equal valid support across scenario maps")
        cells = grid_indices(ds)
        cell_count = int(cells.max()) + 1

        def counts_by_cell(mask):
            return np.bincount(cells[mask], minlength=cell_count)

        eligible = counts_by_cell(valid) >= 3000
        local_positive = {
            name: counts_by_cell(band(ds, name + "_new") & valid) >= 200
            for name in SCENARIOS
        }
        placements = []
        for dy in (-SHIFT_METRES, 0, SHIFT_METRES):
            for dx in (-SHIFT_METRES, 0, SHIFT_METRES):
                reference = warp(positive, geographic, "EPSG:4326", ds, dx, dy) == 1
                reference_cells = (counts_by_cell(reference & valid) >= 200) & eligible
                placements.append({
                    "shift_east_m": dx, "shift_north_m": dy,
                    "reference_positive_cells": int(reference_cells.sum()),
                    "both_positive_cells": {
                        name: int((indicator & reference_cells).sum())
                        for name, indicator in local_positive.items()
                    },
                })
    return {
        "source": {"figure_5_url": FIGURE_URL, "doi": "10.3390/rs18234011",
                   "s2_scene_id": SCENE_ID},
        "input_sha256": {p.name: sha256(p) for p in (figure, scl, masks, roads)},
        "scl_a3_domain_counts_on_10m_grid": scl_counts,
        "figure5_road_check": geolocation,
        "grid_size_metres": 1000,
        "minimum_a3_support_km2_per_cell": 0.3,
        "minimum_positive_area_km2_per_cell_and_map": 0.02,
        "eligible_cells": int(eligible.sum()),
        "a3_positive_eligible_cells": {
            name: int((indicator & eligible).sum()) for name, indicator in local_positive.items()
        },
        "placements": placements,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("figure", "scl", "a3_masks", "roads", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = compare(args.figure, args.scl, args.a3_masks, args.roads)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
