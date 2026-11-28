"""Prepare official, aligned A2 training and validation data for team models."""

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

import numpy as np
import rasterio

from prepare_a1_shared_train import BANDS, OFFICIAL_ARCHIVE_SHA256, build_one, digest, keyed_csv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "quality_checks"))
from check_split import verify


def verify_cached(row, item, cache, output):
    copied = row.copy()
    for path_key, hash_key in (("input_path", "input_sha256"), ("valid_path", "valid_sha256")):
        path = (cache / row[path_key]).resolve()
        if digest(path) != row[hash_key]:
            raise ValueError(f"Shared cache hash mismatch: {path}")
        copied[path_key] = Path(os.path.relpath(path, output)).as_posix()
    if row["label_sha256"] != item["label"]["sha256"]:
        raise ValueError(f"Shared cache reference differs for {row['sample_id']}")
    if Path(row["official_label_path"]).resolve() != Path(item["label"]["path"]).resolve():
        raise ValueError(f"Shared cache reference path differs for {row['sample_id']}")
    return copied


def verify_grid(row, out):
    with rasterio.open(out / row["input_path"]) as x, rasterio.open(out / row["valid_path"]) as mask:
        if (x.crs, x.transform, x.shape) != (mask.crs, mask.transform, mask.shape):
            raise ValueError(f"Different feature and mask grids for {row['sample_id']}")
        if x.descriptions != BANDS or x.shape != (256, 256) or x.crs.to_epsg() != 4326:
            raise ValueError(f"Unexpected feature layout for {row['sample_id']}")
        v = mask.read(1)
        if not np.isin(v, (0, 1)).all() or int(v.sum()) != int(row["common_valid_pixels"]):
            raise ValueError(f"Invalid common support for {row['sample_id']}")
        dn = x.read()
        if not np.isfinite(dn[:, v == 1]).all() or not np.isnan(dn[:, v == 0]).all():
            raise ValueError(f"Values inconsistent with common support for {row['sample_id']}")


def prepare(audit, split_path, shared_cache, output):
    audit_status = json.loads((audit / "attachment_audit.json").read_bytes())
    if audit_status["archive_sha256"] != OFFICIAL_ARCHIVE_SHA256 or audit_status["files_verified_against_tar"] != 3000:
        raise ValueError("A2 input must derive from the completed official attachment audit")
    manifest_path = audit / "manifest.csv"
    manifest = keyed_csv(manifest_path)
    split = keyed_csv(split_path)
    by_id = {str(row["sample_id"]): row for row in map(json.loads, (audit / "raster_metadata.jsonl").read_text(encoding="utf-8").splitlines())}
    if manifest.keys() != by_id.keys() or len(manifest) != 1000:
        raise ValueError("Official manifest and raster metadata disagree")
    qc = verify(manifest_path, split_path, 2000)
    if qc["violations"]:
        raise ValueError("Candidate split failed geometry or duplicates check")
    cache = shared_cache.resolve()
    shared = keyed_csv(cache / "manifest.csv")
    if any(sid not in split or split[sid]["split"] != "train" for sid in shared):
        raise ValueError("Expected shared A1 cache to be a subset of A2 training only")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    tiles = output / "tiles"
    tiles.mkdir()
    rows, counts, reused = [], {}, 0
    for part in ("train", "val"):
        ids = sorted((sid for sid, row in split.items() if row["split"] == part), key=int)
        counts[part] = len(ids)
        for sid in ids:
            if sid in shared:
                row = verify_cached(shared[sid], by_id[sid], cache, output)
                reused += 1
            else:
                row = build_one(sid, manifest[sid], by_id[sid], tiles, scope=f"A2 candidate {part} only")
                for key in ("input_path", "valid_path"):
                    row[key] = f"tiles/{row[key]}"
            verify_grid(row, output)
            rows.append({**row, "split": part, "group_id": split[sid]["group_id"],
                         "split_version": split[sid]["split_version"]})
    with (output / "manifest.csv").open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    result = {
        "status": "VERIFIED_INPUTS", "archive_sha256": OFFICIAL_ARCHIVE_SHA256,
        "audit_manifest_sha256": digest(manifest_path), "split_sha256": digest(split_path),
        "cache_manifest_sha256": digest(cache / "manifest.csv"),
        "output_manifest_sha256": digest(output / "manifest.csv"),
        "tiles": counts, "reused_a1_training_tiles": reused, "new_aligned_tiles": len(rows) - reused,
        "checked_feature_and_mask_pairs": len(rows), "test_tiles_materialized": 0,
        "bands": BANDS, "label_semantics": "UNKNOWN", "model_trained": False,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output / "qc.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "split", "shared_cache", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    prepare(a.audit, a.split, a.shared_cache, a.output)
