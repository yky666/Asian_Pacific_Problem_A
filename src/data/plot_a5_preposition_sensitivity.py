"""Plot the verified A5 replay and its pre-departure decision branches."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import FancyArrowPatch
import numpy as np


def comparison(folder):
    with (folder/"scenario_comparison.csv").open(newline="", encoding="utf-8") as f:
        records = list(csv.DictReader(f))
    quantities = sorted({int(r["prepositioned"]) for r in records})
    percentages = [0, 25, 50, 75, 100]
    cases = ("strict", "central", "broad")
    gap = np.full((len(percentages), len(quantities)), np.nan)
    new_grid = np.full_like(gap, np.nan)
    priority = {k: [] for k in cases}
    for row in records:
        i = percentages.index(int(row["assumed_trapped_pct"]))
        j = quantities.index(int(row["prepositioned"]))
        case = row["scenario"]
        if case == "broad":
            gap[i, j] = float(row["gap"])
            new_grid[i, j] = int(row["newly_served_grids"])
        priority[case].append(100 * float(row["top10_coverage"]))

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.15), layout="constrained",
                            gridspec_kw={"width_ratios": [1.12, 1.12, .78]})
    for ax, values, title, cmap, formatter in (
        (axes[0], gap, "Worst shortfall (rations)", "YlOrBr", lambda v: f"{v:,.0f}"),
        (axes[1], new_grid, "Newly served grids | broad flood", "GnBu", lambda v: str(int(v))),
    ):
        norm = Normalize(np.nanmin(values), np.nanmax(values))
        ax.set_facecolor("#eef0f3")
        ax.imshow(values, cmap=cmap, norm=norm, aspect="auto")
        ax.set(xticks=range(len(quantities)), xticklabels=quantities,
               yticks=range(len(percentages)), yticklabels=[f"{p}%" for p in percentages],
               xlabel="Prepositioned (rations)", ylabel="Assumed trapped share", title=title)
        for i, j in np.ndindex(values.shape):
            val = values[i, j]
            if np.isfinite(val):
                ax.text(j, i, formatter(val), ha="center", va="center", fontsize=8.5,
                        color="white" if norm(val) > .74 else "#172732")
    ax = axes[2]
    rates = [min(priority[k]) for k in cases]
    ax.barh(range(3), rates, color="#2c7185", height=.50)
    for i, (rate, case) in enumerate(zip(rates, cases, strict=True)):
        ax.text(rate+1.7, i, f"{rate:.2f}%", va="center", fontsize=9)
        if abs(rate-max(priority[case])) > 1e-4:
            raise ValueError("Coverage varies within this scenario")
    ax.set(yticks=range(3), yticklabels=["Strict", "Central", "Broad"], xlim=(0, 80),
           title="Top-10 ration coverage", xlabel="Coverage (%)")
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Stock at temporary site 2 and losses after transfer | fixed inventory: 500 rations",
                 fontsize=14, fontweight="bold")
    fig.savefig(folder/"preposition_comparison.png", dpi=200)
    plt.close(fig)


def flow(folder):
    fig, ax = plt.subplots(figsize=(12.3, 5.2), layout="constrained")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    for x, y, label in [
        (.50, .89, "Hold 500 rations at original entrances"),
        (.50, .67, "Pre-departure check\nVerify access, receiving/storage and safe delivery to target grids"),
        (.21, .40, "Any condition unverified or no eligible grid\nKeep stock at the original entrances"),
        (.77, .40, "All conditions verified and a target grid needs supply\nRelease the smallest justified batch"),
        (.77, .13, "After transfer\nDispatch releasable stock and exclude inaccessible quantities"),
    ]:
        ax.text(x, y, label, ha="center", va="center", fontsize=11, linespacing=1.5,
                bbox=dict(boxstyle="round,pad=.55", facecolor="#ecf4f6", edgecolor="#418095"))
    for start, end in [((.5,.83),(.5,.75)),((.43,.59),(.23,.48)),
                       ((.57,.59),(.75,.48)),((.77,.32),(.77,.21))]:
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=15, color="#3d5260"))
    fig.savefig(folder/"predeparture_fallback.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    comparison(args.folder)
    flow(args.folder)
