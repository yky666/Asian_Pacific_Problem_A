"""Recheck A1 water-label sensitivity and paired A2 archived comparisons."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def summarize(rows):
    counts = {key: sum(int(row[key]) for row in rows) for key in ("tp", "fp", "fn")}
    total = {key: sum(float(row[key]) for row in rows) for key in ("label_m2", "prediction_m2", "fp_m2", "fn_m2")}
    return {
        "tiles": len(rows),
        **counts,
        **total,
        "iou": counts["tp"] / sum(counts.values()),
        "area_mae_m2": sum(abs(float(row["prediction_m2"]) - float(row["label_m2"])) for row in rows) / len(rows),
        "signed_area_bias": (total["prediction_m2"] - total["label_m2"]) / total["label_m2"],
    }


def water_sensitivity(validation, rois):
    report = {}
    subtract = {"tp", "fp", "fn", "label_m2", "prediction_m2", "fp_m2", "fn_m2"}
    for model in ("lee", "rf"):
        rows = [row for row in validation if row["split"] == "val" and row["model"] == model]
        water = {
            row["sample_id"]: row for row in rois
            if row["model"] == model and row["landcover_proxy"] == "apparent_open_water"
        }
        assert len(rows) == 136 and len(water) == 4
        assert set(water) <= {row["sample_id"] for row in rows}
        masked = []
        for row in rows:
            revised = dict(row)
            if roi := water.get(row["sample_id"]):
                for key in subtract:
                    cast = int if key in ("tp", "fp", "fn") else float
                    revised[key] = cast(row[key]) - cast(roi[key])
                    assert revised[key] >= -1e-6
            masked.append(revised)
        report[model] = {
            "official_label": summarize(rows),
            "four_water_rois_treated_as_existing_water": summarize(masked),
            "roi_pixels": sum(int(row["valid_px"]) for row in water.values()),
            "roi_label_positive_px": sum(int(row["tp"]) + int(row["fn"]) for row in water.values()),
            "roi_label_positive_m2": sum(float(row["label_m2"]) for row in water.values()),
            "roi_prediction_positive_m2": sum(float(row["prediction_m2"]) for row in water.values()),
        }
    return report


def paired(candidate_rows, base_rows):
    baseline = {row["sample_id"]: row for row in base_rows}
    candidate = {row["sample_id"]: row for row in candidate_rows}
    assert len(candidate) == len(candidate_rows) == len(baseline) == len(base_rows)
    assert candidate.keys() == baseline.keys()
    counts = dict(lower_error=0, equal_error=0, higher_error=0)
    for sample_id, row in candidate.items():
        reference = baseline[sample_id]
        for key in ("label_m2", "valid_m2"):
            assert abs(float(row[key]) - float(reference[key])) < 1e-5
        delta = float(row["absolute_error_m2"]) - float(reference["absolute_error_m2"])
        label = "equal_error" if abs(delta) < 1e-6 else ("lower_error" if delta < 0 else "higher_error")
        counts[label] += 1
    return {"candidate": summarize(candidate_rows), "baseline": summarize(base_rows), **counts}


def audit(root):
    paths = {
        "a1": "runs/a1_candidate_A_corrected_rf_v1/per_tile_metrics.csv",
        "rois": "runs/a1_landcover_diagnostics_v1/roi_metrics.csv",
        "a2_validation": "runs/a2_full_validation_v1/per_tile.csv",
        "a2_holdout": "runs/a2_ai_research_v1/candidate_test_per_tile.csv",
    }
    tables = {key: read_csv(root / path) for key, path in paths.items()}
    groups = defaultdict(list)
    for row in tables["a2_validation"]:
        groups[row["arm"], row["seed"]].append(row)
    rf_validation, = (rows for (arm, _), rows in groups.items() if arm == "rf65")
    terrain = {seed: paired(rows, rf_validation) for (arm, seed), rows in groups.items() if arm == "terrain_history"}
    assert set(terrain) == {"17", "42", "73"}
    rf_test = [row for row in tables["a1"] if row["split"] == "test" and row["model"] == "rf"]
    p1 = [row for row in tables["a2_holdout"] if row["split"] == "test" and row["model"] == "p1"]
    assert len(rf_test) == len(p1) == 164
    return {
        "source_sha256": {path: hashlib.sha256((root / path).read_bytes()).hexdigest() for path in paths.values()},
        "a1_water_roi_scenario_validation": water_sensitivity(tables["a1"], tables["rois"]),
        "a2_p1_vs_rf50_archived_holdout": paired(p1, rf_test),
        "a2_terrain_history_vs_rf65_validation_by_seed": terrain,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(audit(parser.parse_args().root), indent=2))
