"""Summarize A2 validation seeds, geographic strata and previously archived test metrics."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from audit_complete_validation import grade, guarded_divide
from run_validation_ablation import read_csv, write_csv


METRICS = ("mean_absolute_area_error_m2", "rmse_area_m2", "mean_relative_absolute_error_nonzero",
           "weighted_relative_absolute_error", "signed_relative_area_bias", "iou", "dice", "precision", "recall",
           "fp_m2", "fn_m2", "grade_exact_fraction", "grade_sensitivity_cross_fraction")


def average(rows, key):
    values = [float(r[key]) for r in rows if r[key] not in ("", None)]
    return statistics.mean(values) if values else None


def summarized_studies(group_rows, run_index):
    index = defaultdict(list)
    for row in group_rows:
        if row["group"] != "all_val":
            continue
        eligible = int(row["grade_eligible"])
        row["grade_exact_fraction"] = guarded_divide(int(row["grade_exact"]), eligible)
        row["grade_sensitivity_cross_fraction"] = guarded_divide(int(row["grade_sensitivity_cross"]), eligible)
        index[row["study"], row["arm"]].append(row)
    return [{"study": study, "arm": arm, "seed_runs": len(rows),
             "matched_seed_runs": sum(run_index[study, arm, r["seed"]]["within_half_percent"] == "True" for r in rows),
             "max_abs_fn_gap": max(abs(float(run_index[study, arm, r["seed"]]["matched_fn_gap_fraction"])) for r in rows),
             **{metric: average(rows, metric) for metric in METRICS}}
            for (study, arm), rows in index.items()]


def archived_candidate(old, bounds, output):
    read_path = old / "candidate_test_per_tile.csv"
    data = defaultdict(list)
    for row in read_csv(read_path):
        data[row["model"]].append(row)
    rows, confusion = [], []
    for name, items in data.items():
        if len(items) != 164 or len({r["sample_id"] for r in items}) != 164:
            raise ValueError("Archived candidate test records are incomplete")
        matrix = np.zeros((5, 5), dtype="int32")
        for r in items:
            total, valid = float(r["tile_m2"]), float(r["valid_m2"])
            if valid/total >= .9:
                ref, pred = [grade(float(r[k])/total, bounds) for k in ("label_m2", "prediction_m2")]
                matrix[ref, pred] += 1
        fp, fn, tp = [sum(int(r[k]) for r in items) for k in ("fp", "fn", "tp")]
        abs_error = [float(r["absolute_error_m2"]) for r in items]
        ref_area = sum(float(r["label_m2"]) for r in items)
        relative = [float(r["relative_absolute_error"]) for r in items if r["relative_absolute_error"]]
        rows.append({"arm": name, "tiles": len(items), "mae_m2": statistics.mean(abs_error),
                     "wape": sum(abs_error)/ref_area, "macro_relative_area_error": statistics.mean(relative),
                     "signed_relative_bias": sum(float(r["signed_error_m2"]) for r in items)/ref_area,
                     "iou": tp/(tp+fp+fn), "dice": 2*tp/(2*tp+fp+fn), "precision": tp/(tp+fp), "recall": tp/(tp+fn),
                     "grade_eligible": int(matrix.sum()), "grade_exact": int(matrix.trace()),
                     "reference_grade_4": int(matrix[4].sum())})
        for i in range(5):
            for j in range(5):
                confusion.append({"arm": name, "grade_reference": i, "grade_pred": j, "count": int(matrix[i, j])})
    write_csv(output / "archived_candidate_test_metrics.csv", rows)
    write_csv(output / "archived_candidate_test_confusion.csv", confusion)


def per_location(items, lookup):
    geo = defaultdict(list)
    across_seeds = defaultdict(list)
    for row in items:
        study, arm, seed, sid = (row[k] for k in ("study", "arm", "seed", "sample_id"))
        geo[study, arm, seed, lookup[sid]].append(row)
        across_seeds[study, arm, sid].append(row)
    by_geo, stability = [], []
    for (study, arm, seed, region), rows in geo.items():
        pred = sum(float(r["prediction_m2"]) for r in rows)
        ref = sum(float(r["label_m2"]) for r in rows)
        by_geo.append({"study": study, "arm": arm, "seed": seed, "region": region, "tiles": len(rows),
                       "mae_m2": average(rows, "absolute_error_m2"), "fp_m2": sum(float(r["fp_m2"]) for r in rows),
                       "fn_m2": sum(float(r["fn_m2"]) for r in rows), "signed_area_bias": guarded_divide(pred-ref, ref)})
    for (study, arm, sid), rows in across_seeds.items():
        if len(rows) < 2:
            continue
        area = [float(r["prediction_m2"]) for r in rows]
        grades = [int(r["grade_pred"]) for r in rows if r["grade_pred"]]
        stability.append({"study": study, "arm": arm, "sample_id": sid, "seeds": len(rows),
                          "prediction_area_sd_m2": statistics.stdev(area), "predicted_area_range_m2": max(area)-min(area),
                          "grade_min": min(grades) if grades else None, "grade_max": max(grades) if grades else None,
                          "grade_varies_between_seeds": bool(grades and max(grades) != min(grades))})
    return by_geo, stability


def plots(summary, confusion, output):
    chosen = {
        ("a1_reference", "rf65"): "A1 RF",
        ("a2_explainable_gam_v1", "gam_a1"): "GAM",
        ("a2_ai_research_v1", "w1"): "CNN W1 (archived)",
        ("a2_weight_validation_v1", "w1"): "CNN W1 (3 seeds)",
        ("a2_landcover_routing_v1", "atlas_experts"): "Land-cover experts",
        ("a2_environment_followup_v1", "terrain_history"): "Terrain + water history",
    }
    index = {(r["study"], r["arm"]): r for r in summary}
    fig, axes = plt.subplots(1, 3, figsize=(12.3, 4.4), layout="constrained")
    labels = list(chosen.values())
    base = np.arange(len(labels))
    for ax, metric, xlabel in zip(axes, ("mean_absolute_area_error_m2", "iou", "grade_exact_fraction"),
                                  ("Area MAE (km² / tile)", "Pixel IoU", "Exact intensity grade share"), strict=True):
        factor = 1e6 if metric.endswith("_m2") else 1
        ax.barh(base, [index[k][metric]/factor for k in chosen], color=["#66768a", "#a87947", "#166457",
                                                                       "#539080", "#925278", "#1b75a4"])
        ax.set_yticks(base, labels if ax == axes[0] else [])
        ax.invert_yaxis()
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", alpha=.24)
    fig.suptitle("A2 full validation · 136 tiles · matched total missed area")
    fig.savefig(output / "comparison_overview.png", dpi=160)
    plt.close(fig)

    plot_grade_confusion(confusion, output)


def plot_grade_confusion(confusion, output):
    fig, axes = plt.subplots(1, 2, figsize=(9.1, 4.9), layout="constrained")
    for ax, (key, title) in zip(axes, ((("a2_ai_research_v1", "w1"), "CNN W1, seed 42"),
                                      (("a2_environment_followup_v1", "terrain_history"), "Terrain + history, seed 42")),
                               strict=True):
        matrix = np.zeros((5, 5))
        for r in confusion:
            if (r["study"], r["arm"]) == key and r["seed"] == "42":
                matrix[int(r["grade_reference"]), int(r["grade_pred"])] = int(r["tiles"])
        ax.pcolormesh(np.arange(6)-.5, np.arange(6)-.5, matrix, cmap="Blues", vmin=0)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{int(matrix[i,j])}", ha="center", va="center", fontsize=13,
                        color="white" if matrix[i,j] > matrix.max()*.58 else "#142139")
        ax.set_xticks(range(5), ("0", "I", "II", "III", "IV"))
        ax.set_yticks(range(5), ("0", "I", "II", "III", "IV"))
        ax.set_xlabel("Predicted intensity grade")
        ax.set_ylabel("Official-label-based grade")
        ax.set_title(title, fontsize=13)
        ax.tick_params(labelsize=12)
    fig.savefig(output / "grade_confusion.png", dpi=170)
    fig.savefig(output / "grade_confusion.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main(data, split, old, output):
    output.mkdir(parents=True, exist_ok=False)
    scope = json.loads((data / "scope.json").read_bytes())
    if scope["test_read"]:
        raise ValueError("Expected only validation results")
    group = read_csv(data / "by_group.csv")
    per_tile = read_csv(data / "per_tile.csv")
    confusion = read_csv(data / "grade_confusion.csv")
    runs = {(r["study"], r["arm"], r["seed"]): r for r in read_csv(data / "runs_manifest.csv")}
    if len(runs) != scope["runs"] or len(per_tile) != scope["validation_tiles"] * len(runs):
        raise ValueError("Incomplete per-tile audit")
    lookup = {r["sample_id"]: r["group_id"] for r in read_csv(split) if r["split"] == "val"}
    index = defaultdict(set)
    for r in per_tile:
        index[r["study"],r["arm"],r["seed"]].add(r["sample_id"])
    if any(ids != set(lookup) for ids in index.values()):
        raise ValueError("Run is missing validation tiles")
    summary = summarized_studies(group, runs)
    write_csv(output / "model_summary.csv", summary)
    regional, seed_variation = per_location(per_tile, lookup)
    write_csv(output / "by_geographic_group.csv", regional)
    write_csv(output / "seed_grade_sensitivity.csv", seed_variation)
    archived_candidate(old, scope["grade_bounds_training_only"], output)
    plots(summary, confusion, output)
    print(f"Verified {len(runs)} validation runs of {len(lookup)} tiles and {len(summary)} distinct configurations")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "split", "old", "output"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    main(a.data, a.split, a.old, a.output)
