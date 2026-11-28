"""Verify local public GIS inputs against the Hengzhou search area."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import osmium
import rasterio
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds
from shapely.geometry import LineString, box, shape


def fingerprint(path):
    with path.open("rb") as stream:
        return {"file": path.as_posix(), "bytes": path.stat().st_size,
                "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def check_osm(path, bounds):
    focus = box(*bounds)
    counts = Counter()
    for item in osmium.FileProcessor(path).with_locations():
        if not item.is_way() or not item.tags.get("highway"):
            continue
        if any(not node.location.valid() for node in item.nodes):
            counts["ways_with_missing_node_locations_in_provincial_pbf"] += 1
            continue
        coords = [(node.lon, node.lat) for node in item.nodes]
        if len(coords) < 2:
            continue
        x, y = zip(*coords)
        if min(x) > bounds[2] or max(x) < bounds[0] or min(y) > bounds[3] or max(y) < bounds[1]:
            continue
        if LineString(coords).intersects(focus):
            counts["highway_ways_intersecting_reservoir_search_box"] += 1
            if item.tags.get("bridge"):
                counts["intersecting_ways_with_bridge_tag"] += 1
    if not counts["highway_ways_intersecting_reservoir_search_box"]:
        raise ValueError("No highway ways found in search box")
    return {**fingerprint(path), "counts": counts}


def check_boundary(path, bounds, out):
    collection = json.loads(path.read_bytes())
    matches = [item for item in collection["features"] if item["properties"]["shapeName"] == "Heng County"
               and shape(item["geometry"]).intersects(box(*bounds))]
    if len(matches) != 1 or not shape(matches[0]["geometry"]).is_valid:
        raise ValueError("Expected one valid historical Heng County geometry")
    candidate = out / "heng_county_2017_geoboundaries_candidate.geojson"
    candidate.write_text(json.dumps({"type": "FeatureCollection", "features": matches}), encoding="utf-8")
    return {**fingerprint(path), "features_in_source": len(collection["features"]),
            "selected": matches[0]["properties"], "candidate": fingerprint(candidate),
            "candidate_bounds": shape(matches[0]["geometry"]).bounds}


def check_population(path, bounds, out, expected_bytes):
    if path.stat().st_size != expected_bytes:
        raise ValueError(f"WorldPop file incomplete, expected {expected_bytes} bytes")
    with rasterio.open(path) as raster:
        bbox = transform_bounds("EPSG:4326", raster.crs, *bounds)
        extent = from_bounds(*bbox, raster.transform)
        c0, r0 = int(np.floor(extent.col_off)), int(np.floor(extent.row_off))
        c1 = int(np.ceil(extent.col_off + extent.width))
        r1 = int(np.ceil(extent.row_off + extent.height))
        win = Window(c0, r0, c1 - c0, r1 - r0)
        if not win.intersection(Window(0, 0, raster.width, raster.height)) == win:
            raise ValueError("City search box not fully covered")
        data = raster.read(1, window=win, masked=True)
        if not data.count() or not np.isfinite(data.compressed()).all() or (data.compressed() < 0).any():
            raise ValueError("Invalid population counts in search box")
        profile = raster.profile
        profile.update(width=data.shape[1], height=data.shape[0], transform=raster.window_transform(win),
                       compress="deflate", tiled=False, blockxsize=None, blockysize=None)
        dest = out / (path.stem + "_city_search_box.tif")
        if dest.exists():
            raise FileExistsError(dest)
        with rasterio.open(dest, "w", **profile) as target:
            target.write(data.filled(raster.nodata), 1)
            target.update_tags(units="estimated people per cell", source_file=path.name)
        with rasterio.open(dest) as check:
            if not np.ma.allequal(data, check.read(1, masked=True)):
                raise ValueError("WorldPop crop changes the source values")
        return {**fingerprint(path), "crs": str(raster.crs), "pixelsize": raster.res,
                "nodata": raster.nodata, "metadata": raster.tags(), "crop": fingerprint(dest),
                "valid_cells": int(data.count()), "crop_bounds": rasterio.windows.bounds(win, raster.transform)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("osm", "boundary", "population"))
    parser.add_argument("input", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument("--expected-bytes", type=int)
    args = parser.parse_args()
    config = json.loads(Path("configs/data/hengzhou.json").read_bytes())
    out = Path("data/processed/gis")
    out.mkdir(parents=True, exist_ok=True)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    if args.kind == "osm":
        result = check_osm(args.input, config["reservoir_search_bbox"])
    elif args.kind == "boundary":
        result = check_boundary(args.input, config["reservoir_search_bbox"], out)
    else:
        if args.expected_bytes is None or args.expected_bytes <= 0:
            parser.error("population requires --expected-bytes from download metadata")
        result = check_population(args.input, config["city_search_bbox"], out, args.expected_bytes)
    result["checked_at_utc"] = datetime.now(timezone.utc).isoformat()
    with args.log.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
