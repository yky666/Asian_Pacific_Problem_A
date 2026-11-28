"""Verify transferred public assets and summarize eligible SAR catalog footprints."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import rasterio
from shapely.geometry import box, shape

from check_gis_sources import check_osm


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def raster_check(path):
    with rasterio.open(path) as source:
        bands = []
        for band in source.indexes:
            numeric = 0
            minimum, maximum = np.inf, -np.inf
            for _, win in source.block_windows(band):
                v = source.read(band, window=win, masked=True).compressed()
                if len(v):
                    if not np.isfinite(v).all():
                        raise ValueError(f"Non-finite unmasked pixels in {path}")
                    numeric += len(v)
                    minimum, maximum = min(minimum, float(v.min())), max(maximum, float(v.max()))
            if numeric == 0:
                raise ValueError(f"Empty raster band in {path}")
            bands.append({"index": band, "valid_pixels": numeric, "min": minimum, "max": maximum})
        return {"crs": str(source.crs), "shape": source.shape, "transform": list(source.transform)[:6],
                "resolution": source.res, "dtypes": source.dtypes, "nodata": source.nodata,
                "gdal_scale_offset": list(zip(source.scales, source.offsets, strict=True)), "bands": bands}


def main(inventory, output):
    expected = json.loads(inventory.read_bytes())
    footprint = json.loads(Path("configs/data/hengzhou.json").read_bytes())
    focal = box(*footprint["reservoir_search_bbox"])
    city = box(*footprint["city_search_bbox"])
    manifest = []
    for entry in expected:
        path = Path(entry["path"])
        if not path.is_file() or path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
            raise ValueError(f"Local/server asset mismatch: {path}")
        manifest.append(entry)
    rasters = {r["path"]: raster_check(Path(r["path"])) for r in manifest if r["path"].endswith(".tif")}
    osm = check_osm(Path("data/raw/gis/guangxi-260101.osm.pbf"), footprint["reservoir_search_bbox"])
    boundaries = {}
    for r in manifest:
        if r["path"].endswith(".geojson") and r["path"].startswith("data/"):
            v = json.loads(Path(r["path"]).read_bytes())
            features = [shape(item["geometry"]) for item in v["features"]]
            boundaries[r["path"]] = {"features": len(features), "invalid": sum(not a.is_valid for a in features),
                                      "city_bbox_intersections": sum(a.intersects(city) for a in features)}

    asf = {}
    for name in ("s1", "opera", "nisar"):
        features = json.loads(Path(f"logs/download/asf_v1/{name}.json").read_bytes())["features"]
        levels = Counter()
        focal_items, radiometric_items = [], []
        for item in features:
            p = item["properties"]
            level = p.get("processingLevel", "")
            levels[level] += 1
            if not item.get("geometry"):
                continue
            geom = shape(item["geometry"])
            if not geom.is_valid:
                geom = geom.buffer(0)
            intersect = geom.intersection(focal).area / focal.area
            record = {"id": p.get("sceneName"), "level": level, "start": p.get("startTime"),
                      "catalog_polarization": p.get("mainBandPolarization") or p.get("polarization"),
                      "focal_footprint_overlap_fraction_deg2": intersect, "bounds": geom.bounds}
            if intersect > 0:
                focal_items.append(record)
            if level == "GCOV":
                radiometric_items.append(record)
        asf[name] = {"count": len(features), "product_counts": levels, "focal_items": focal_items,
                     "gcov_candidates": radiometric_items}

    result = {"checked_at_utc": datetime.now(timezone.utc).isoformat(),
              "verified_files": len(manifest), "verified_bytes": sum(r["bytes"] for r in manifest),
              "public_data_file_count": sum(r["path"].startswith(("data/raw/", "data/processed/")) for r in manifest),
              "inventory_sha256": digest(inventory), "raster_full_reads": rasters, "osm": osm,
              "boundary": boundaries, "archived_asf_search": asf}
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Verified {len(manifest)} files, fully decoded {len(rasters)} TIFFs", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inventory", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    main(a.inventory, a.output)
