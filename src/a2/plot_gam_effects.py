"""Plot the learned additive log-odds terms, centered at each training median."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("curves", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    with a.curves.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["arm"] == "gam_prior"]
    names = {"lee_sar": "Lee-filtered SAR DN", "sar_mean_5": "SAR local mean DN",
             "sar_std_5": "SAR local variation DN", "red": "Red DN", "green": "Green DN",
             "blue": "Blue DN", "pre_event_water_score": "Pre-event water evidence"}
    seeds = tuple(dict.fromkeys(r["seed"] for r in rows))
    fig, axes = plt.subplots(2, 4, figsize=(11, 5), layout="constrained")
    fig.suptitle("A2 spline additive model · training-fitted feature effects")
    for ax, (feature, label) in zip(axes.flat, names.items()):
        for seed in seeds:
            current = [r for r in rows if r["seed"] == seed and r["feature"] == feature]
            ax.plot([float(r["raw_feature_value"]) for r in current],
                    [float(r["logit_change_from_training_median"]) for r in current], label=f"Seed {seed}")
        ax.axhline(0, c=".54", lw=.7, ls="--")
        ax.set_xlabel(label)
        ax.grid(axis="y", alpha=.25)
    axes[0, 0].set_ylabel("Change in log-odds")
    axes[1, 0].set_ylabel("Change in log-odds")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[1, 3].axis("off")
    axes[1, 3].legend(handles, labels, loc="center", frameon=False)
    fig.savefig(a.output, dpi=160, bbox_inches="tight")
