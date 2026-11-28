"""Independently score saved A1 masks against official labels and audit the split."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import rasterio

from check_split import verify

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "a1"))
from replay_team_rf import aggregate, cell_areas, digest, keyed_csv, measure


def audit(manifest_path, split_path, labels, run, output):
    split_qc = verify(manifest_path, split_path, 2000)
    if split_qc["violations"]:
        raise ValueError(split_qc["violations"])
    manifest, split = keyed_csv(manifest_path), keyed_csv(split_path)
    run_config = json.loads((run/"run.json").read_bytes())
    if digest(manifest_path) != run_config["manifest_sha256"] or digest(split_path) != run_config["split_sha256"]:
        raise ValueError("Split or manifest differs from the archived run")
    with (run/"per_tile_metrics.csv").open(newline="", encoding="utf-8") as f:
        old = {(r["sample_id"], r["split"], r["model"]): r for r in csv.DictReader(f)}

    rows = []
    for subset in ("val", "test"):
        expected = {sid for sid, r in split.items() if r["split"] == subset}
        if {p.stem for p in (run/subset).glob("*.tif")} != expected:
            raise ValueError(f"Prediction membership differs for {subset}")
        for sid in sorted(expected):
            label_path = labels/f"label_{sid}.tif"
            with rasterio.open(run/subset/f"{sid}.tif") as pred, rasterio.open(label_path) as ref:
                if (pred.transform, pred.crs, pred.shape) != (ref.transform, ref.crs, ref.shape):
                    raise ValueError(f"Prediction is off the official grid for {sid}")
                score, rf, lee, support = pred.read()
                valid = support == 1
                y = ref.read(1)
                if hashlib.sha256(y.tobytes()).hexdigest() != manifest[sid]["label_pixel_sha256"]:
                    raise ValueError(f"Official label pixels differ for {sid}")
                if not valid.any() or not np.isin(y, [0, 1]).all() or not np.isin(support, [0, 1]).all():
                    raise ValueError(f"Invalid labels or support for {sid}")
                if not np.array_equal((score > .5)[valid], (rf == 1)[valid]):
                    raise ValueError(f"Saved RF decisions differ from the frozen cutoff for {sid}")
                if not np.isin(rf[valid], [0, 1]).all() or not np.isin(lee[valid], [0, 1]).all():
                    raise ValueError(f"Non-binary prediction for {sid}")
                areas = cell_areas(ref)
                for name, mask in (("lee", lee), ("rf", rf)):
                    row = measure(sid, subset, name, mask == 1, y == 1, valid, areas)
                    reference = old.pop((sid, subset, name))
                    for key, value in row.items():
                        if isinstance(value, (int, float)) and not np.isclose(value, float(reference[key]), atol=1e-5, rtol=1e-12):
                            raise ValueError(f"Archived value differs for {sid}, {name}, {key}")
                    if abs(row["prediction_m2"]-row["label_m2"]-row["fp_m2"]+row["fn_m2"]) > 1e-6:
                        raise ValueError("Area conservation failed")
                    rows.append(row)
    if old:
        raise ValueError("Unexpected archive rows")
    metrics = {}
    for subset in ("val", "test"):
        metrics[subset] = {}
        for model in ("lee", "rf"):
            group = [r for r in rows if r["split"] == subset and r["model"] == model]
            summary = aggregate(group)
            summary.update({k: sum(r[k] for r in group) for k in ("fp_m2", "fn_m2", "signed_error_m2")})
            summary["wape"] = sum(r["absolute_error_m2"] for r in group)/summary["label_m2"]
            metrics[subset][model] = summary
    counts = Counter(r["split"] for r in split.values())
    output.mkdir(parents=True, exist_ok=False)
    with (output/"per_tile_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    report = dict(split=split_qc, split_sizes=dict(counts), labels=len(manifest),
        prediction_rasters=len(rows)//2, recomputed_rows=len(rows), metrics=metrics,
        audited_input_sha256={"manifest": digest(manifest_path), "split": digest(split_path),
                              "archived_metrics": digest(run/"per_tile_metrics.csv")},
        label_scope="Official Attachment 1 label-1 reference. Creation protocol is unavailable.",
        run_config=run_config)
    (output/"summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Verified spatial split and {len(rows)} records directly from {len(rows)//2} prediction rasters.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest_path", "split_path", "labels", "run", "output"):
        parser.add_argument(name, type=Path)
    audit(**vars(parser.parse_args()))
