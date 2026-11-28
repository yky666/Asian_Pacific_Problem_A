"""Inventory completed A3 deliveries without extracting or changing source files."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import rasterio
from rasterio.warp import transform_bounds
from shapely.geometry import box


def inspect_raster(path, aoi):
    with rasterio.open(path) as src:
        gcps, gcp_crs = src.gcps
        crs = src.crs or gcp_crs
        geo = src.crs and not src.transform.is_identity
        bounds = transform_bounds(src.crs, "EPSG:4326", *src.bounds) if geo else None
        fraction = box(*bounds).intersection(aoi).area / aoi.area if bounds else None
        return {"crs": str(crs) if crs else None, "shape": src.shape, "dtypes": src.dtypes,
                "bands": src.descriptions, "nodata": src.nodata, "gcp_count": len(gcps),
                "has_rpc": src.rpcs is not None, "wgs84_bbox": bounds, "aoi_bbox_fraction": fraction,
                "pixel_size": src.res if geo else None}


def inspect(path, aoi, verify_crc):
    before = path.stat()
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    result = {"file": str(path.resolve()), "bytes": before.st_size, "sha256": digest}
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            members = [entry for entry in archive.infolist() if not entry.is_dir()]
            normalized = [PurePosixPath(entry.filename.replace("\\", "/")) for entry in members]
            if any(not item.parts or item.is_absolute() or ".." in item.parts or ":" in item.parts[0]
                   for item in normalized):
                raise ValueError(f"Unsafe archive member in {path.name}")
            if len({str(item).casefold() for item in normalized}) != len(normalized):
                raise ValueError(f"Duplicate archive member in {path.name}")
            if verify_crc and (bad := archive.testzip()):
                raise ValueError(f"CRC mismatch for {bad} in {path.name}")
            result["zip_crc_verified"] = verify_crc
            result["members"] = [{"name": entry.filename, "bytes": entry.file_size, "crc32": f"{entry.CRC:08x}"}
                                 for entry in members]
    else:
        result["raster"] = inspect_raster(path, aoi)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"File changed while reading: {path.name}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="+", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/data/hengzhou.json"))
    parser.add_argument("--verify-crc", action="store_true")
    args = parser.parse_args()
    aoi = box(*json.loads(args.config.read_bytes())["reservoir_search_bbox"])
    allowed = {".zip", ".tif", ".tiff", ".img"}
    if any(path.suffix.lower() not in allowed for path in args.input):
        parser.error("Provide completed ZIP archives or rasters")
    files = [inspect(path, aoi, args.verify_crc) for path in args.input]
    print(json.dumps({"delivery_status": "INVENTORIED", "files": files}, indent=2))
