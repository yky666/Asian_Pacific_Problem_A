"""Validate the team's proposed splits against official attachment footprints."""

import argparse
import csv
import json
from pathlib import Path

from rasterio.warp import transform_geom
from shapely import from_wkt
from shapely.geometry import mapping, shape
from shapely.strtree import STRtree


def read_keyed_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    keyed = {row["sample_id"]: row for row in rows}
    if len(rows) != len(keyed):
        raise ValueError(f"Repeated sample IDs in {path}")
    return keyed


def verify(manifest_path, split_path, buffer_m):
    manifest = read_keyed_csv(manifest_path)
    proposal = read_keyed_csv(split_path)
    if manifest.keys() != proposal.keys():
        raise ValueError("Split must account for each attachment sample, using excluded when needed")
    active_splits = {"train", "val", "test"}
    if {row["split"] for row in proposal.values()} - (active_splits | {"excluded"}):
        raise ValueError("Unexpected split values")
    if not active_splits.issubset({row["split"] for row in proposal.values()}):
        raise ValueError("Each of train, val and test requires assigned samples")
    if len({row["split_version"] for row in proposal.values()}) != 1 or any(
        not row["split_version"].strip() for row in proposal.values()
    ):
        raise ValueError("Use a single nonempty split_version")
    ids = [sid for sid, row in proposal.items() if row["split"] != "excluded"]
    seen = {}
    problems = []
    for sid in ids:
        row = proposal[sid]
        if row["group_id"].strip().lower() in {"", "unknown"}:
            raise ValueError(f"Missing geographic group for {sid}")
        checks = {"group_id": row["group_id"],
                  "optical": manifest[sid]["optical_pixel_sha256"],
                  "sar": manifest[sid]["sar_pixel_sha256"]}
        for kind, value in checks.items():
            first = seen.setdefault((kind, value), sid)
            if proposal[first]["split"] != row["split"]:
                problems.append({"pair": [first, sid], "check": kind})
    geometries = [shape(transform_geom(manifest[sid]["crs"], "EPSG:32650",
                                        mapping(from_wkt(manifest[sid]["union_footprint_wkt"]))))
                  for sid in ids]
    tree = STRtree(geometries)
    for left, right in tree.query(geometries, predicate="dwithin", distance=buffer_m).T:
        if left >= right or proposal[ids[left]]["split"] == proposal[ids[right]]["split"]:
            continue
        intersection = geometries[left].intersection(geometries[right])
        if buffer_m or intersection.area > 0:
            problems.append({"pair": [ids[left], ids[right]], "check": "spatial",
                             "distance_m": geometries[left].distance(geometries[right]),
                             "intersection_m2": intersection.area})
    return {"projection": "EPSG:32650", "buffer_m": buffer_m, "violations": problems,
            "note": "Event identity and near-duplicate content require additional independent verification."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("--buffer-m", type=float, required=True)
    args = parser.parse_args()
    if not 0 <= args.buffer_m < float("inf"):
        parser.error("--buffer-m must be finite and nonnegative")
    result = verify(args.manifest, args.split, args.buffer_m)
    print(json.dumps(result, indent=2))
    raise SystemExit(bool(result["violations"]))
