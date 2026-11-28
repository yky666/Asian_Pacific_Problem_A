"""Prepare candidate A4 units, population totals and OSM source layers."""

import argparse
import csv
import json
from math import floor, isclose
from pathlib import Path
import sys

import numpy as np
import osmium
from pyproj import Transformer
import rasterio
from rasterio.windows import from_bounds
from shapely import STRtree, transform
from shapely.geometry import LineString, Point, box, mapping, shape

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "quality_checks"))
from check_gis_sources import fingerprint


def project(src, dst):
    return Transformer.from_crs(src, dst, always_xy=True).transform


def grid(region, size):
    left, bottom, right, top = region.bounds
    return [(f"utm49_{size}_{x}_{y}", cut) for x in range(floor(left / size), floor(right / size) + 1)
            for y in range(floor(bottom / size), floor(top / size) + 1)
            if (cut := box(x * size, y * size, (x + 1) * size, (y + 1) * size).intersection(region)).area > 0]


def allocate_population(path, region, units, direct_parts=None):
    geometries = [geom for _, geom in units]
    lookup = STRtree(geometries)
    direct = STRtree(direct_parts) if direct_parts is not None else None
    metrics = np.zeros((len(units), 2))
    direct_total = 0.0
    with rasterio.open(path) as src:
        to_native = project("EPSG:32649", src.crs)
        to_metric = project(src.crs, "EPSG:32649")
        extent = from_bounds(*transform(region, to_native, interleaved=False).bounds, src.transform)
        roi = rasterio.windows.Window(floor(extent.col_off) - 1, floor(extent.row_off) - 1,
                                      int(np.ceil(extent.width)) + 3, int(np.ceil(extent.height)) + 3)
        win = roi.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
        counts = src.read(1, window=win, masked=True)
        affine = src.window_transform(win)
        for row, col in np.argwhere(~np.ma.getmaskarray(counts)):
            value = float(counts[row, col])
            if not np.isfinite(value) or value < 0:
                raise ValueError("Invalid WorldPop count")
            pixel = box(*(affine * (col, row)), *(affine * (col + 1, row + 1)))
            pixel = transform(pixel, to_metric, interleaved=False)
            if direct is None:
                direct_area = pixel.intersection(region).area
            else:
                direct_area = sum(pixel.intersection(direct_parts[i]).area
                                  for i in direct.query(pixel, predicate="intersects"))
            direct_total += value * direct_area / pixel.area
            for index in lookup.query(pixel, predicate="intersects"):
                overlap = pixel.intersection(geometries[index]).area
                metrics[index] += (value * overlap / pixel.area, overlap)
    if not isclose(metrics[:, 0].sum(), direct_total, abs_tol=1e-6):
        raise ValueError("Population allocation failed mass conservation")
    return metrics, direct_total


def scan_osm(path, focus):
    roads, facilities = [], []
    for item in osmium.FileProcessor(path).with_locations():
        tags = item.tags
        road = item.is_way() and tags.get("highway")
        medical = tags.get("amenity") in {"hospital", "clinic"} or tags.get("healthcare") in {"hospital", "clinic"}
        shelter = tags.get("emergency") == "shelter"
        if not (road or medical or shelter):
            continue
        props = {key: tags.get(key) for key in ("name", "highway", "bridge", "oneway", "amenity",
                                               "healthcare", "emergency")}
        props["osm_id"] = item.id
        if item.is_node() and item.location.valid():
            point = Point(item.lon, item.lat)
            if focus.covers(point):
                facilities.append((point, {**props, "osm_type": "node", "verified_for_use": False}))
        if not item.is_way() or any(not node.location.valid() for node in item.nodes):
            continue
        locations = [(node.lon, node.lat) for node in item.nodes]
        if len(locations) < 2:
            continue
        line = LineString(locations)
        if road and (clipped := line.intersection(focus)).length > 0:
            roads.append((clipped, props))
        if (medical or shelter) and (clipped := line.intersection(focus)).length > 0:
            facilities.append((clipped, {**props, "osm_type": "way", "verified_for_use": False}))
    return roads, facilities


def write_geojson(path, features):
    data = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": mapping(geom), "properties": props} for geom, props in features]}
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def prepare(root, output):
    cfg = root / "configs/data/hengzhou.json"
    focus = box(*json.loads(cfg.read_bytes())["reservoir_search_bbox"])
    forward = project("EPSG:4326", "EPSG:32649")
    backward = project("EPSG:32649", "EPSG:4326")
    region = transform(focus, forward, interleaved=False)
    pop, = (root / "data/processed/gis").glob("*100m*city_search_box.tif")
    pop_coarse, = (root / "data/processed/gis").glob("*1km*city_search_box.tif")
    osm, = (root / "data/raw/gis").glob("*.osm.pbf")
    boundary = root / "data/processed/gis/heng_county_2017_geoboundaries_candidate.geojson"
    historic, = json.loads(boundary.read_bytes())["features"]
    roads, facilities = scan_osm(osm, focus)
    output.mkdir(parents=True, exist_ok=False)
    roads = [(geom, {**props, "length_m": transform(geom, forward, interleaved=False).length}) for geom, props in roads]
    write_geojson(output / "roads_source.geojson", roads)
    write_geojson(output / "facility_candidates.geojson", facilities)
    write_geojson(output / "aoi_candidate.geojson", [(focus, {"unit_id": "liulan_search_box", "status": "candidate"})])
    county = transform(shape(historic["geometry"]), forward, interleaved=False)
    summary = {"sources": [fingerprint(p) for p in (cfg, pop, pop_coarse, osm, boundary)], "area_m2": region.area,
               "area_crs": "EPSG:32649", "roads": len(roads), "road_length_m": sum(pr["length_m"] for _, pr in roads),
               "bridges": sum(bool(pr["bridge"]) and pr["bridge"] != "no" for _, pr in roads),
               "facility_objects_osm": len(facilities), "facility_completeness": "UNKNOWN",
               "historical_county_overlap_fraction": county.intersection(region).area / region.area,
               "population_assumption": "Uniform density within each valid modeled WorldPop count cell",
               "dynamic_state": "WAIT_A3", "grid_variants": {}}
    for size in (1000, 2000):
        units = grid(region, size)
        assert isclose(sum(geom.area for _, geom in units), region.area, abs_tol=1e-5)
        metrics, total = allocate_population(pop, region, units)
        coarse, coarse_total = allocate_population(pop_coarse, region, units)
        fields = ("unit_id", "unit_area_m2", "population_coverage_fraction", "population_total_est",
                  "population_1km_coverage_fraction", "population_1km_total_est",
                  "valid_area_m2", "flood_area_m2", "flood_ratio", "flood_grade", "exposed_population_est",
                  "building_exposure", "road_flood_length_m", "hospital_access", "risk_score", "priority", "state")
        with (output / f"unit_indicators_{size}m.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields, restval="NA")
            writer.writeheader()
            for (unit_id, geom), (people, support), (coarse_people, coarse_support) in zip(units, metrics, coarse):
                writer.writerow(dict(unit_id=unit_id, unit_area_m2=geom.area,
                                     population_coverage_fraction=min(1.0, support / geom.area),
                                     population_total_est=float(people) if support > 0 else "NA",
                                     population_1km_coverage_fraction=min(1.0, coarse_support / geom.area),
                                     population_1km_total_est=float(coarse_people) if coarse_support > 0 else "NA",
                                     state="WAIT_A3"))
        write_geojson(output / f"risk_units_{size}m.geojson",
                      [(transform(geom, backward, interleaved=False), {"unit_id": unit_id}) for unit_id, geom in units])
        summary["grid_variants"][str(size)] = {"units": len(units), "population_total_est": total,
                                              "population_covered_fraction": float(metrics[:, 1].sum() / region.area),
                                              "population_1km_total_est": coarse_total,
                                              "population_1km_covered_fraction": float(coarse[:, 1].sum() / region.area)}
    (output / "source_qc.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    prepare(args.root, args.output)
