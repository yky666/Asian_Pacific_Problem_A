"""Preserve the Earth Search response and read native-resolution S2 windows."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re

import numpy as np
import rasterio
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds
import requests


SEARCH = "https://earth-search.aws.element84.com/v1/search"
DATES = "2026-06-01T00:00:00Z/2026-07-09T15:59:59Z"
BANDS = ("red", "green", "blue", "nir", "swir16", "scl")
# Land or water classes used solely for the cloud-screening audit.
CLEAR_CLASSES = (4, 5, 6)


class HttpRangeFile(io.RawIOBase):
    """Expose a public COG as a seekable file with bounded HTTP range reads."""

    block_size = 256 * 1024

    def __init__(self, url):
        self.session = requests.Session()
        self.url = url
        self.position = 0
        self.blocks = {}
        with self.session.get(url, headers={"Range": "bytes=0-0"}, timeout=(8, 25)) as response:
            if response.status_code != 206:
                raise OSError(f"Range unavailable, HTTP {response.status_code}: {url}")
            self.size = int(response.headers["Content-Range"].rsplit("/", 1)[1])
            self.etag = response.headers.get("ETag")

    def close(self):
        self.session.close()
        super().close()

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        origins = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}
        position = origins[whence] + offset
        if position < 0:
            raise OSError("Negative seek")
        self.position = position
        return position

    def read(self, size=-1):
        end = self.size if size < 0 else min(self.position + size, self.size)
        data = bytearray()
        while self.position < end:
            index, offset = divmod(self.position, self.block_size)
            if index not in self.blocks:
                start = index * self.block_size
                stop = min(start + self.block_size, self.size) - 1
                headers = {"Range": f"bytes={start}-{stop}"}
                if self.etag:
                    headers["If-Match"] = self.etag
                with self.session.get(self.url, headers=headers, timeout=(8, 25)) as response:
                    if response.status_code != 206 or response.headers.get("Content-Range") != (
                        f"bytes {start}-{stop}/{self.size}"
                    ) or len(response.content) != stop - start + 1:
                        raise OSError(f"Unexpected range response: {self.url}")
                    if len(self.blocks) >= 64:
                        self.blocks.pop(next(iter(self.blocks)))
                    self.blocks[index] = response.content
            chunk = self.blocks[index][offset:offset + end - self.position]
            data.extend(chunk)
            self.position += len(chunk)
        return bytes(data)


def read_window(asset, bbox):
    href = asset["href"]

    def opener(path, *args, **kwargs):
        if Path(path).name != "asset.tif":
            raise FileNotFoundError(path)
        return HttpRangeFile(href)

    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        with rasterio.open("asset.tif", opener=opener) as source:
            projected = transform_bounds("EPSG:4326", source.crs, *bbox, densify_pts=21)
            pixels = from_bounds(*projected, source.transform)
            col, row = int(np.floor(pixels.col_off)), int(np.floor(pixels.row_off))
            width = int(np.ceil(pixels.col_off + pixels.width)) - col
            height = int(np.ceil(pixels.row_off + pixels.height)) - row
            win = Window(col, row, width, height).intersection(Window(0, 0, source.width, source.height))
            profile = source.profile.copy()
            profile.update(width=int(win.width), height=int(win.height), transform=source.window_transform(win),
                           compress="deflate", tiled=False, blockxsize=None, blockysize=None)
            return source.read(1, window=win), profile


def save_window(item, band, bbox, out):
    assets = item["assets"]
    values, profile = read_window(assets[band], bbox)
    path = out / f"{item['id']}_{band}.tif"
    if path.exists():
        raise FileExistsError(path)
    with rasterio.open(path, "w", **profile) as output:
        output.write(values, 1)
        output.set_band_description(1, band)
        output.update_tags(source_url=assets[band]["href"], scene_id=item["id"],
                           acquisition_time_utc=item["properties"]["datetime"])
        scale_info = assets[band].get("raster:bands", [{}])[0]
        if "scale" in scale_info:
            output.scales = (scale_info["scale"],)
        if "offset" in scale_info:
            output.offsets = (scale_info["offset"],)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    with rasterio.open(path) as product:
        if not np.array_equal(values, product.read(1)):
            raise ValueError(f"Saved pixel check failed: {path}")
    return {"file": str(path), "sha256": digest, "bytes": path.stat().st_size,
            "href": assets[band]["href"], "crs": str(profile["crs"]),
            "profile_nodata": profile["nodata"], "height": values.shape[0],
            "width": values.shape[1], "pixel_size": [profile["transform"].a, -profile["transform"].e],
            "asset_raster_bands": assets[band].get("raster:bands", []),
            "counts": dict(Counter(map(int, values.ravel()))) if band == "scl" else None}


def scan(requested_id, log_dir):
    config = json.loads(Path("configs/data/hengzhou.json").read_text(encoding="utf-8"))
    bbox = config["reservoir_search_bbox"]
    response = requests.get(SEARCH, params={"collections": "sentinel-2-l2a", "datetime": DATES,
                                            "bbox": ",".join(map(str, bbox)), "limit": 50},
                            timeout=(10, 25))
    response.raise_for_status()
    query_url = response.url
    pages = []
    visited = {query_url}
    while True:
        data = response.json()
        pages.append(data)
        more = next((link for link in data["links"] if link["rel"] == "next"), None)
        if not more:
            break
        if more["href"] in visited or len(pages) >= 10:
            raise ValueError("Earth Search pagination did not terminate")
        visited.add(more["href"])
        response = requests.get(more["href"], timeout=(10, 25))
        response.raise_for_status()
    (log_dir / "stac_search.json").write_text(json.dumps(pages, indent=2), encoding="utf-8")
    out = Path("data/processed/remote_sensing/earth_search")
    out.mkdir(parents=True, exist_ok=True)
    scenes = [item for page in pages for item in page["features"]
              if re.fullmatch(r"S2[A-C]_49QCF_\d{8}_\d+_L2A", item["id"])]
    if requested_id:
        scenes = [item for item in scenes if item["id"] == requested_id]
        if len(scenes) != 1:
            raise ValueError(f"Requested scene missing: {requested_id}")

    def check(item):
        row = {"scene_id": item["id"], "utc": item["properties"]["datetime"],
               "tile_cloud_percent": item["properties"].get("eo:cloud_cover")}
        try:
            if requested_id:
                asset_dir = out / requested_id
                asset_dir.mkdir(exist_ok=False)
                row["assets"] = {band: save_window(item, band, bbox, asset_dir) for band in BANDS}
            else:
                values, _ = read_window(item["assets"]["scl"], bbox)
                row["scl_href"] = item["assets"]["scl"]["href"]
                row["scl_histogram"] = dict(Counter(map(int, values.ravel())))
                row["clear_scl_fraction_in_raster_window"] = float(np.isin(values, CLEAR_CLASSES).mean())
        except (ValueError, OSError, requests.RequestException, rasterio.errors.RasterioError) as error:
            row["error"] = str(error)
        return row

    with ThreadPoolExecutor(max_workers=4) as executor:
        rows = list(executor.map(check, scenes))
    metadata = {"query_url": query_url, "checked_at_utc": datetime.now(timezone.utc).isoformat(),
                "search_bbox": bbox, "scl_clear_screening_classes": CLEAR_CLASSES,
                "rows": rows}
    (log_dir / "window_qc.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"{len(rows)} records, {sum('error' in row for row in rows)} read errors")
    if rows and all("error" in row for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log_dir", type=Path)
    parser.add_argument("--scene")
    args = parser.parse_args()
    args.log_dir.mkdir(parents=True, exist_ok=False)
    scan(args.scene, args.log_dir)
