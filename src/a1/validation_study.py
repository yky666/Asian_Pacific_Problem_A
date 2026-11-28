"""Validation-only sampling-budget and feature-group runs for the existing A1 RF."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from replay_team_rf import (FEATURES, PARAMETERS, RF_THRESHOLD, SEED, digest, keyed_csv,
                            load, measure, save, aggregate, verify)


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def summarize(records):
    metrics = aggregate(records)
    if not metrics["zero_positive_tiles"]:
        metrics["fp_m2_on_zero_positive"] = None
    return metrics


def run(audit, split_path, reference, output, jobs):
    manifest_path = audit / "manifest.csv"
    source = keyed_csv(manifest_path)
    split = keyed_csv(split_path)
    meta = {str(r["sample_id"]): r for r in map(json.loads, (audit / "raster_metadata.jsonl").read_text(encoding="utf-8").splitlines())}
    provenance = json.loads((reference / "run.json").read_bytes())
    if (digest(split_path) != provenance["split_sha256"]
            or digest(manifest_path) != provenance["manifest_sha256"]
            or provenance["rf_parameters"] != PARAMETERS
            or provenance["rf_threshold"] != RF_THRESHOLD):
        raise ValueError("Study settings differ from reference run")
    if verify(manifest_path, split_path, 2000)["violations"]:
        raise ValueError("Cross-set QC failed")
    train_ids = sorted((i for i, row in split.items() if row["split"] == "train"), key=int)
    val_ids = sorted((i for i, row in split.items() if row["split"] == "val"), key=int)
    output.mkdir(parents=True, exist_ok=False)
    base = [r for r in rows(reference / "per_tile_metrics.csv") if r["split"] == "val" and r["model"] == "rf"]
    if {r["sample_id"] for r in base} != set(val_ids):
        raise ValueError("Reference validation IDs differ")
    base_summary = json.loads((reference / "summary.json").read_bytes())["val"]["rf"]
    if not base_summary["zero_positive_tiles"]:
        base_summary["fp_m2_on_zero_positive"] = None
    summary = {"status": "RUNNING", "started_at_utc": datetime.now(timezone.utc).isoformat(),
               "scope": "Validation only, official label 1; no new test predictions",
               "base_run": reference.name, "split_sha256": digest(split_path),
               "parameters": PARAMETERS, "rf_threshold": RF_THRESHOLD,
               "variants": {"full_2000": {"training_pixels": provenance["training_pixels"], **base_summary}}}
    save(output / "summary.json", summary)

    rng = np.random.default_rng(SEED)
    extended_rng = np.random.default_rng(SEED + 1)
    samples, labels, sizes = [], [], []
    for sid in train_ids:
        x, y, support, _, _ = load(source[sid], meta[sid])
        allowed = np.flatnonzero(support)
        first = rng.choice(allowed, min(2000, len(allowed)), replace=False)
        remaining = np.setdiff1d(allowed, first, assume_unique=True)
        more = extended_rng.choice(remaining, min(6000, len(remaining)), replace=False)
        chosen = np.concatenate((first, more))
        samples.append(x.reshape(len(FEATURES), -1)[:, chosen].T)
        labels.append(y.ravel()[chosen])
        sizes.append(len(first))
    if sum(sizes) != provenance["training_pixels"]:
        raise ValueError("Original 2k sampling prefix mismatch")
    validation = [(sid, load(source[sid], meta[sid])) for sid in val_ids]
    for name, budget, cols in (("full_4000", 4000, [0, 1, 2, 3, 4, 5]),
                               ("full_8000", 8000, [0, 1, 2, 3, 4, 5]),
                               ("sar_2000", 2000, [0, 1, 2]),
                               ("lee_rgb_2000", 2000, [0, 3, 4, 5])):
        x = np.concatenate([a[:budget, cols] for a in samples])
        y = np.concatenate([a[:budget] for a in labels])
        model = RandomForestClassifier(n_jobs=jobs, **PARAMETERS)
        print(f"{name}: fitting {len(y):,} pixels", flush=True)
        model.fit(x, y)
        file = output / f"{name}.joblib"
        joblib.dump(model, file, compress=3)
        metrics, predictions = [], {}
        for sid, (feat, target, support, area, _) in validation:
            prob = np.full(target.shape, np.nan, dtype="float32")
            prob[support] = model.predict_proba(feat[cols][:, support].T)[:, 1]
            predictions[sid] = prob
            metrics.append(measure(sid, "val", name, prob > RF_THRESHOLD, target, support, area))
        np.savez_compressed(output / f"{name}_val_scores.npz", **predictions)
        with (output / f"{name}_val_metrics.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(metrics[0]))
            w.writeheader()
            w.writerows(metrics)
        summary["variants"][name] = {"training_pixels": len(y), "features": [FEATURES[i] for i in cols],
                                     "model_sha256": digest(file), **summarize(metrics)}
        save(output / "summary.json", summary)
        print(f"{name}: validation complete", flush=True)
    summary["status"] = "COMPLETED"
    summary["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    save(output / "summary.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "split", "reference", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--jobs", type=int, default=6)
    a = p.parse_args()
    run(a.audit, a.split, a.reference, a.output, a.jobs)
