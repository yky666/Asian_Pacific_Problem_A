"""Export A1 validation-only error rankings for A2 design."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def build(predictions, split, run_file, output):
    reference = json.loads(run_file.read_bytes())
    split_hash = hashlib.sha256(split.read_bytes()).hexdigest()
    if reference["status"] != "COMPLETED" or split_hash != reference["split_sha256"]:
        raise ValueError("Expected the candidate split used in the reference run")
    expected = {r["sample_id"] for r in read_csv(split) if r["split"] == "val"}
    rows = [r for r in read_csv(predictions) if r["split"] == "val" and r["model"] == "rf"]
    if len(rows) != len(expected) or {r["sample_id"] for r in rows} != expected:
        raise ValueError("Validation IDs do not match the candidate")
    result = []
    for r in rows:
        tp, fp, fn = map(int, (r["tp"], r["fp"], r["fn"]))
        result.append(dict(sample_id=r["sample_id"], split="val",
                           label_positive_fraction=float(r["label_m2"]) / float(r["valid_m2"]),
                           common_coverage_fraction=float(r["valid_m2"]) / float(r["tile_m2"]),
                           iou=tp / (tp + fp + fn) if tp + fp + fn else None,
                           fp_m2=float(r["fp_m2"]), fn_m2=float(r["fn_m2"]),
                           signed_area_error_m2=float(r["signed_error_m2"]),
                           absolute_area_error_m2=float(r["absolute_error_m2"])))
    for field in ("fp_m2", "fn_m2", "absolute_area_error_m2"):
        for i, row in enumerate(sorted(result, key=lambda r: (-r[field], r["sample_id"])), 1):
            row[field.removesuffix("_m2") + "_rank"] = i
    result.sort(key=lambda row: row["absolute_area_error_rank"])
    output.mkdir(parents=True, exist_ok=False)
    with (output / "validation_cases.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    (output / "source.json").write_text(json.dumps({
        "source_run": run_file.parent.name, "split_sha256": split_hash,
        "prediction_metrics_sha256": hashlib.sha256(predictions.read_bytes()).hexdigest(),
        "rows": len(result), "scope": "validation diagnostics only", "label_semantics": "UNKNOWN",
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("predictions", "split", "run_file", "output"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    build(a.predictions, a.split, a.run_file, a.output)
