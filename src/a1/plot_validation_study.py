"""Plot validation budget and feature controls without inspecting test results."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(summary_path, output):
    summary = json.loads(summary_path.read_bytes())
    if summary["status"] != "COMPLETED":
        raise ValueError("Expected a completed validation study")
    items = summary["variants"]
    experiments = (["full_2000", "full_4000", "full_8000"],
                   ["sar_2000", "lee_rgb_2000", "full_2000"])
    labels = (["2,000", "4,000", "8,000"], ["SAR stats", "Lee + RGB", "All six"])
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), layout="constrained")
    for col, (keys, ticks) in enumerate(zip(experiments, labels)):
        for row, (field, scale, title) in enumerate((
            ("mae_per_tile_m2", 1e6, "Tile area MAE (km²)"),
            ("iou", 1, "Pooled IoU"),
        )):
            ax = axes[row, col]
            values = [items[key][field] / scale for key in keys]
            positions = np.arange(len(values))
            ax.bar(positions, values, color=["#73a8b6", "#528da0", "#285f76"])
            ax.set_xticks(positions, ticks)
            ax.set_ylim(0, max(values) * 1.2)
            ax.set_ylabel(title)
            for pos, val in zip(positions, values):
                ax.text(pos, val, f"{val:.4f}", ha="center", va="bottom", fontsize=9)
    axes[0, 0].set_title("Pixels per training tile (cap)")
    axes[0, 1].set_title("Feature groups at 2,000 cap")
    fig.suptitle("A1 random forest · 136 validation tiles · score threshold 0.5")
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("summary", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    plot(a.summary, a.output)
