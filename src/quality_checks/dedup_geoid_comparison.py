"""Freeze GEOID cohorts by footprint, image checksum, and source-scene independence."""

import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as parquet
from shapely import STRtree, from_wkb, normalize, to_wkb


def tile(row):
    return f"{row['event_id']}-{row['tile_id']}-{row['bbox_id']}"


def scenes(rows):
    return {product for row in rows for layer in ("s1_post_products", "s2_pre_products")
            for product in row[layer] or []}


def run(root):
    catalog = {tile(row): row for row in parquet.read_table(root/"tile_catalog.parquet").to_pylist()}
    with gzip.open(root/"shard_index.json.gz", "rt") as handle:
        shards = json.load(handle)["shards"]
    hashes = defaultdict(dict)
    for shard in shards:
        layer = shard["path"].split("/")[-2]
        if layer not in {"s1rtc", "s2l2a"}:
            continue
        for path, (_, _, checksum) in zip(shard["members"], shard["member_index"], strict=True):
            name = Path(path).name
            if layer == "s2l2a" or "_post_" in name:
                hashes[name.split("_", 1)[0]][layer] = checksum

    original = {}
    for split in ("train", "test"):
        with (root/f"event_safe_{split}_manifest.csv").open(newline="", encoding="utf-8") as handle:
            original[split] = list(csv.DictReader(handle))
    train_scenes = scenes(catalog[tile(row)] for row in original["train"])
    blocked = {row["event_id"] for row in original["test"]
               if train_scenes & scenes([catalog[tile(row)]])}

    summary = {"removed_test_events_shared_source_scene": sorted(blocked), "cohorts": {}}
    checked = {}

    def priority(row):
        key = tile(row)
        invalid = catalog[key]["invalid_pixel_frac"]
        return (1 if invalid is None else invalid, key)

    for split, rows in original.items():
        seen = set()
        selected = []
        removed = []
        candidates = sorted(rows, key=priority)
        geometries = [from_wkb(catalog[tile(row)]["geometry"]) for row in candidates]
        tree = STRtree(geometries)
        accepted = set()
        for i, (row, geom) in enumerate(zip(candidates, geometries, strict=True)):
            key = tile(row)
            attrs = hashes[key]
            if len(attrs) != 2:
                raise ValueError(f"Missing pinned input checksums for {key}")
            footprint = to_wkb(normalize(geom))
            tokens = {("footprint", footprint), *attrs.items()}
            if split == "test" and row["event_id"] in blocked:
                removed.append({"tile": key, "reason": "shared_source_scene_event"})
            elif matches := tokens & seen:
                removed.append({"tile": key, "reason": sorted(kind for kind, _ in matches)})
            else:
                overlapping = [int(j) for j in tree.query(geom, predicate="intersects") if j in accepted
                    and row["event_id"] == candidates[j]["event_id"]
                    and geom.intersection(geometries[j]).area > min(geom.area, geometries[j].area)*1e-6]
                if overlapping:
                    removed.append({"tile": key, "reason": "same_event_partial_overlap",
                                    "retained_neighbours": [tile(candidates[j]) for j in sorted(overlapping)]})
                    continue
                accepted.add(i)
                seen.update(tokens)
                selected.append(row)
        destination = root/f"deduplicated_{split}_manifest.csv"
        with destination.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(sorted(selected, key=tile))
        checked[split] = (seen, scenes(catalog[tile(row)] for row in selected))
        summary["cohorts"][split] = {"initial_tiles": len(rows), "retained_tiles": len(selected),
            "retained_events": len({row["event_id"] for row in selected}), "removed": removed,
            "manifest_sha256": hashlib.sha256(destination.read_bytes()).hexdigest()}
    if checked["train"][0] & checked["test"][0] or checked["train"][1] & checked["test"][1]:
        raise ValueError("Public train/test inputs still share locations, image checksums or scenes")
    (root/"deduplication_v3.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path)
    run(parser.parse_args().metadata)
