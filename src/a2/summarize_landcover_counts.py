"""Collapse paired seed results for the A2 land-cover class-count ablation."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run_validation_ablation import read_csv, write_csv


SETTINGS = (
    ("k1", 1, "a2_landcover_fine_seeded_v2", "Shared model"),
    ("k2", 2, "a2_landcover_counts_k2_v1", "Water/wetland vs land"),
    ("k3", 3, "a2_landcover_counts_k3_v1", "Water, wetland, land"),
    ("k4_merged_water", 4, "a2_landcover_four_seeded_v2", "4A · merged water"),
    ("k4_water_split", 4, "a2_landcover_counts_k4_water_split_v1", "4B · split water"),
    ("k5", 5, "a2_landcover_five_seeded_v2", "5 · split water"),
    ("k6", 6, "a2_landcover_counts_k6_v1", "6 · split grassland"),
    ("k7", 7, "a2_landcover_counts_k7_v1", "7 · add bare cover"),
    ("fine_reference", 7, "a2_landcover_fine_seeded_v2", "Original fine map"),
)
ARMS = ("atlas_feature", "atlas_experts", "rgb_stage1_experts", "rgb_stage1_soft")
KEYS = ("fp_m2", "fn_m2", "mean_absolute_area_error_m2", "iou", "precision", "recall",
        "dice", "weighted_relative_absolute_error", "signed_relative_area_bias")


def figures(rows, output):
    shown = [r for r in rows if r["id"] != "fine_reference"]
    order = [x[0] for x in SETTINGS if x[0] != "fine_reference"]
    names = ["1", "2", "3", "4A", "4B", "5", "6", "7"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), layout="constrained")
    for ax, metric, error, ylabel, factor in (
        (axes[0], "mean_absolute_area_error_m2", "mae_sd_m2", "Tile area MAE (km²)", 1e6),
        (axes[1], "iou", "iou_sd", "Pixel IoU", 1),
    ):
        for arm, label, color in (("atlas_experts", "Historical-map routing", "#006c79"),
                                  ("rgb_stage1_soft", "RGB probability-weighted experts", "#a64e17")):
            ordered = [next(r for r in shown if r["id"] == name and (r["arm"] == arm or name == "k1"))
                       for name in order]
            ax.errorbar(np.arange(len(order)), [r[metric] / factor for r in ordered],
                        yerr=[r[error] / factor for r in ordered], color=color, marker="o", capsize=3,
                        lw=1.8, label=label)
        ax.set_xticks(np.arange(len(names)), names)
        ax.set_xlabel("Land-cover grouping (4A merges water and wetland)")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=.22)
    axes[1].legend(loc="lower right", frameon=False)
    fig.suptitle("A2 class-count ablation · 136 validation tiles · matched missed area")
    fig.savefig(output / "class_count_ablation.png", dpi=165)
    plt.close(fig)


def process(runs, output):
    output.mkdir(parents=True, exist_ok=False)
    rows, per_seed, proofs = [], [], {}
    expected_split = None
    for name, k, folder, label in SETTINGS:
        root = runs / folder
        audit = runs / f"{folder}_audit"
        scope = json.loads((audit / "scope.json").read_bytes())
        if scope["test_read"] or scope["validation_tiles"] != 136:
            raise ValueError(f"Not the frozen validation comparison: {folder}")
        expected_split = expected_split or scope["split_sha256"]
        if expected_split != scope["split_sha256"]:
            raise ValueError("Candidate split mismatch")
        base = {str(seed): scope["source_hashes"][f"seed_{seed}_pooled_val_scores.npy"]
                for seed in (42, 17, 73)}
        proofs[name] = base
        source = read_csv(audit / "by_group.csv")
        coverage = read_csv(root / "experts_support.csv")
        if name != "k1":
            active = {seed: sum(r["seed"] == seed and r["trained_expert"] == "True" for r in coverage)
                      for seed in base}
            if set(active.values()) != {k}:
                raise ValueError(f"The actual number of fitted land-cover experts differs: {name}/{active}")
        thresholds = {(r["arm"], r["seed"]): r for r in read_csv(audit / "run_thresholds.csv")}
        for arm in (("pooled",) if name == "k1" else ARMS):
            for group in ("all_val", "a1_area_error_q4", "rf_ambiguity_top_quartile",
                          "top10_fn_rf50", "1438", "1074", "1577"):
                selected = [r for r in source if r["arm"] == arm and r["group"] == group]
                if {r["seed"] for r in selected} != set(base):
                    raise ValueError(f"Missing paired cases: {name}/{arm}/{group}")
                for r in selected:
                    per_seed.append({"id": name, "class_count": k, **r})
                if group != "all_val":
                    continue
                measures = {m: [float(x[m]) for x in selected] for m in KEYS}
                grades = [int(x["grade_exact"])/int(x["grade_eligible"]) for x in selected]
                sensitivity = [int(x["grade_sensitivity_cross"])/int(x["grade_eligible"]) for x in selected]
                rows.append({"id": name, "class_count": k, "setting": label, "arm": arm,
                             **{m: mean(v) for m, v in measures.items()},
                             "mae_sd_m2": stdev(measures["mean_absolute_area_error_m2"]),
                             "iou_sd": stdev(measures["iou"]), "grade_accuracy": mean(grades),
                             "grade_crossing_share": mean(sensitivity),
                             "max_abs_fn_gap": max(abs(float(thresholds[arm, r["seed"]]["matched_fn_gap_fraction"]))
                                                   for r in selected)})
    write_csv(output / "model_summary.csv", rows)
    write_csv(output / "per_seed_and_group.csv", per_seed)
    (output / "scope.json").write_text(json.dumps({
        "status": "COMPLETE", "test_read": False, "split_sha256": expected_split, "matched_runs": len(rows) * 3,
        "validation_tiles": 136, "pooled_scores_identical": all(x == proofs["k1"] for x in proofs.values()),
        "pooled_score_sha256": proofs,
    }, indent=2))
    figures(rows, output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    process(a.runs, a.output)
