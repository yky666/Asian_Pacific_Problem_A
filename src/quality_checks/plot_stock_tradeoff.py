"""Render the broad-scenario stock transfer trade-off from the archived sweep."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator


def main():
    root = Path(__file__).resolve().parents[2]
    path = root / "runs/a5_preposition_sensitivity_v1/scenario_comparison.csv"
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    broad = {(int(row["prepositioned"]), int(row["assumed_trapped_pct"])): row
             for row in rows if row["scenario"] == "broad"}

    baseline = float(broad[0, 0]["gap"])
    amounts = sorted({amount for amount, _ in broad if amount > 0})
    shares = sorted({share for _, share in broad})
    gap_increases = np.array([
        [float(broad[amount, share]["gap"]) - baseline for amount in amounts]
        for share in shares
    ])
    trapped = [[int(broad[amount, share]["trapped"]) for amount in amounts] for share in shares]
    np.testing.assert_allclose(gap_increases, trapped, rtol=0, atol=0.001)
    grids = np.array([
        [int(broad[amount, share]["newly_served_grids"]) for amount in amounts]
        for share in shares
    ])
    for row in rows:
        key = int(row["prepositioned"]), int(row["assumed_trapped_pct"])
        if float(row["gap"]) > float(broad[key]["gap"]) + 0.001:
            raise ValueError(f"The broad scenario does not have the largest gap for {key}")
    milestones = []
    for i, counts in enumerate(grids):
        matches = np.flatnonzero(counts >= 2)
        if matches.size:
            milestones.append((i, int(matches[0])))
    print(f"Verified {len(broad)} stock/loss settings.")
    print("First tested batches reaching at least two extra grids:",
          [(shares[i], amounts[j]) for i, j in milestones])

    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(7.6, 2.63))
        colors = ("#596067", "#0072B2", "#009E73", "#A35B00", "#80366C")
        markers = ("o", "s", "^", "D", "P")
        for share, gaps, color, marker in zip(shares, gap_increases, colors, markers, strict=True):
            left.plot([0, *amounts], [0, *gaps], color=color, marker=marker, ms=3.8, lw=1.6)
            left.text(amounts[-1] + 4, round(gaps[-1]), f"{share}%", color=color, va="center",
                      fontsize=9, fontweight="semibold")
        left.set(xlim=(-4, 178), ylim=(-8, 160), xlabel="Rations prepositioned",
                 ylabel="Additional unmet rations")
        left.set_title("A  |  Cost of trapped stock", loc="left", fontweight="bold")
        left.set_xticks([0, *amounts][::2])
        left.yaxis.set_major_locator(MaxNLocator(5))
        left.grid(axis="y", color="#dddddd", linewidth=.65)
        left.set_axisbelow(True)

        palette = matplotlib.colors.ListedColormap(["#f0f4f6", "#d3e6e6", "#abd2cf", "#589c9b", "#17666e"])
        if grids.min() < 0 or grids.max() >= palette.N:
            raise ValueError("Update the integer palette for the archived grid-count range")
        right.imshow(grids, cmap=palette, aspect="auto", vmin=-.5, vmax=palette.N-.5)
        for (row, column), count in np.ndenumerate(grids):
            right.text(column, row, str(count), ha="center", va="center",
                       color="white" if count >= 3 else "#173843", fontweight="semibold")
        for row, column in milestones:
            right.add_patch(Rectangle((column - .46, row - .44), .92, .88,
                                      fill=False, ec="#A24800", lw=1.6))
        right.set_xticks(range(len(amounts)), amounts)
        right.set_yticks(range(len(shares)), [f"{share}%" for share in shares])
        right.set(xlabel="Rations prepositioned", ylabel="Assumed trapped share")
        right.set_title("B  |  Newly served grids", loc="left", fontweight="bold")
        right.tick_params(length=0)
        for spine in right.spines.values():
            spine.set_visible(False)
        fig.subplots_adjust(left=.083, right=.985, bottom=.19, top=.87, wspace=.48)
        fig.savefig(root / "paper/figures/a5_stock_tradeoff.png", dpi=300, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    main()
