"""Query public catalog metadata and fetch the checksum-verified OSM snapshot."""

import argparse
import csv
import hashlib
import io
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import osmium
import requests
from shapely.geometry import box, shape


COLLECTIONS = ("sentinel-1-grd", "sentinel-2-l2a")
TIMEZONE_BJT = timezone(timedelta(hours=8))


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def request(url, **kwargs):
    return requests.get(url, timeout=(12, 40), **kwargs)


def query_catalog(config, destination, log):
    bbox = config["city_search_bbox"]
    focus = box(*config["reservoir_search_bbox"])
    rows = []
    for collection in COLLECTIONS:
        for phase, dates in config["windows_utc"].items():
            params = {"collections": collection, "bbox": ",".join(map(str, bbox)),
                      "datetime": dates, "limit": 100}
            response = request(config["cdse_search"], params=params)
            response.raise_for_status()
            pages = []
            while True:
                page = response.json()
                pages.append(page)
                more = next((link for link in page["links"] if link["rel"] == "next"), None)
                if more is None:
                    break
                if more.get("method", "GET") != "GET":
                    raise ValueError("Unsupported STAC pagination method")
                response = request(more["href"])
                response.raise_for_status()
            save_json(destination / f"{collection}_{phase}.json", pages)
            features = [item for page in pages for item in page["features"]]
            log.append({"provider": "CDSE", "url": response.url, "http": response.status_code,
                        "collection": collection, "phase": phase, "features": len(features)})
            for item in features:
                p = item["properties"]
                timestamp = p["datetime"]
                geom = item["geometry"]
                footprint = shape(geom) if geom else None
                rows.append({
                    "scene_id": item["id"], "sensor": p.get("platform", collection),
                    "product_level": p.get("processing:level", collection.rsplit("-", 1)[1].upper()),
                    "phase_query": phase, "time_utc": timestamp,
                    "time_bjt": datetime.fromisoformat(timestamp).astimezone(TIMEZONE_BJT).isoformat(),
                    "polarization": "|".join(p.get("sar:polarizations", [])) or "UNKNOWN",
                    "relative_orbit": p.get("sat:relative_orbit", "UNKNOWN"),
                    "pass": p.get("sat:orbit_state", "UNKNOWN"),
                    "footprint": json.dumps(geom, separators=(",", ":")),
                    "aoi_coverage": "UNKNOWN",
                    "search_bbox_overlap_fraction_deg2": round(footprint.intersection(focus).area / focus.area, 6)
                    if footprint is not None else "UNKNOWN",
                    "valid_fraction": "UNKNOWN", "scene_cloud_percent": p.get("eo:cloud_cover", "UNKNOWN"),
                    "spatial_resolution": p.get("gsd", "UNKNOWN"), "pixel_spacing": "UNKNOWN",
                    "file_path": "UNKNOWN", "source_id": "cdse-" + collection,
                    "qc_status": "DISCOVERED",
                    "stac_item_url": next((link["href"] for link in item["links"] if link["rel"] == "self"), ""),
                })
    with (destination / "scene_catalog.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: (row["time_utc"], row["scene_id"])))


def probe_sources(config, destination, log):
    for name, url in (
        ("ncdc", config["ncdc_url"]), ("noda", config["noda_url"]),
        ("worldpop", config["worldpop_url"]),
        ("geoboundaries_adm3", config["boundaries_api"] + "ADM3/"),
        ("geoboundaries_adm4", config["boundaries_api"] + "ADM4/"),
    ):
        try:
            with request(url, stream=True, headers={"Range": "bytes=0-16383"} if name == "worldpop" else {}) as response:
                row = {"provider": name, "url": response.url, "http": response.status_code,
                       "content_range": response.headers.get("Content-Range"),
                       "content_length": response.headers.get("Content-Length"),
                       "content_type": response.headers.get("Content-Type")}
                if name.startswith("geoboundaries") and response.ok:
                    save_json(destination / f"{name}.json", response.json())
                if name == "worldpop" and response.ok:
                    chunk = next(response.iter_content(16), b"")
                    row["first_bytes_hex"] = chunk.hex()
                log.append(row)
        except requests.RequestException as error:
            log.append({"provider": name, "url": url, "error": str(error)})


def fetch_osm(url, destination, log):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with request(url + ".md5") as response:
        response.raise_for_status()
        checksum_text = response.text
        expected = checksum_text.split()[0]
    if len(expected) != 32 or any(c not in "0123456789abcdefABCDEF" for c in expected):
        raise ValueError("Unexpected provider MD5 format")
    partial = destination.with_suffix(".pbf.part")
    if not destination.exists():
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        with request(url, stream=True, headers=headers) as response:
            response.raise_for_status()
            append = response.status_code == 206 and offset > 0
            if response.status_code == 206 and not response.headers.get("Content-Range", "").startswith(
                f"bytes {offset}-"
            ):
                raise ValueError("Unexpected HTTP Content-Range")
            with partial.open("ab" if append else "wb") as stream:
                for block in response.iter_content(1024 * 1024):
                    stream.write(block)
        with partial.open("rb") as stream:
            if hashlib.file_digest(stream, "md5").hexdigest() != expected.lower():
                raise ValueError(f"Provider MD5 mismatch: {partial}")
        partial.rename(destination)
    with destination.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != expected.lower():
            raise ValueError(f"Provider MD5 mismatch: {destination}")
        stream.seek(0, io.SEEK_SET)
        sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    reader = osmium.io.Reader(str(destination))
    try:
        header = reader.header()
        bbox = str(header.box())
        replication_timestamp = header.get("osmosis_replication_timestamp")
    finally:
        reader.close()
    log.append({"provider": "Geofabrik", "url": url, "status": "CHECKSUM_AND_HEADER_OK",
                "metadata_bbox": bbox, "replication_timestamp": replication_timestamp,
                "checksum_url": url + ".md5", "md5": expected, "sha256": sha256,
                "bytes": destination.stat().st_size, "file": destination.as_posix()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("catalog", "sources", "osm"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    config = json.loads(Path("configs/data/hengzhou.json").read_text(encoding="utf-8"))
    log = []
    try:
        if args.task == "catalog":
            query_catalog(config, args.output, log)
        elif args.task == "sources":
            probe_sources(config, args.output, log)
        else:
            fetch_osm(config["osm_url"], Path("data/raw/gis/guangxi-260101.osm.pbf"), log)
    except Exception as error:
        log.append({"status": "FAILED", "error": str(error)})
        raise
    finally:
        save_json(args.output / "http_log.json", {"checked_at_utc": datetime.now(timezone.utc).isoformat(),
                                                 "entries": log})
