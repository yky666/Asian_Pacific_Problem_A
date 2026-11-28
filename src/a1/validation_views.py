"""Render validation imagery, reference labels, and candidate errors at native scale."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import rasterio

from replay_team_rf import keyed_csv, on_label_grid


def stretched(rgb):
    lo, hi = np.nanpercentile(rgb, (2, 98))
    if hi <= lo:
        hi = lo + 1
    return np.moveaxis(np.nan_to_num(np.clip((rgb - lo) / (hi - lo), 0, 1)) ** 0.8, 0, 2)


def optical(sid, manifest):
    row = manifest[sid]
    with rasterio.open(row["label_path"]) as ref, rasterio.open(row["optical_path"]) as rgb:
        aligned, _ = on_label_grid(rgb, ref, (1, 2, 3))
    return stretched(aligned)


def gallery(manifest, run, output):
    tiles = sorted((p.stem for p in (run / "val").glob("*.tif")), key=int)
    indexes = np.linspace(0, len(tiles) - 1, 20, dtype=int)
    fig, axes = plt.subplots(4, 5, figsize=(15, 12), layout="constrained")
    for ax, i in zip(axes.flat, indexes):
        sid = tiles[i]
        ax.imshow(optical(sid, manifest))
        ax.set(title=sid, xticks=np.arange(0, 256, 32), yticks=np.arange(0, 256, 32))
        ax.tick_params(labelsize=6)
        ax.grid(color="#f4f5f5", alpha=0.21, linewidth=0.6)
    fig.suptitle("A1 validation · pre-event optical imagery · pixel coordinates", fontsize=15)
    fig.savefig(output / "validation_rgb_contact.png", dpi=125)
    plt.close(fig)


def error_panel(manifest, run, output, selected):
    fig, axes = plt.subplots(len(selected), 5, figsize=(14, 2.65 * len(selected)),
                             squeeze=False, layout="constrained")
    colors = ["#f5f5f4", "#387a91", "#e7893d", "#a44977", "#363636"]
    labels = ["Correct non-positive", "True positive", "False positive", "False negative", "Invalid"]
    for sid, panels in zip(selected, axes):
        p = run / "val" / f"{sid}.tif"
        with rasterio.open(p) as pred, rasterio.open(manifest[sid]["label_path"]) as ref, rasterio.open(manifest[sid]["sar_path"]) as source_sar:
            score, mask, _, support = pred.read()
            sar, _ = on_label_grid(source_sar, ref, (1,))
            truth = ref.read(1) == 1
        valid = support == 1
        estimate = mask == 1
        confusion = np.select([~valid, estimate & truth, estimate & ~truth, ~estimate & truth],
                              [4, 1, 2, 3], default=0)
        panels[0].imshow(optical(sid, manifest))
        panels[1].imshow(sar[0], cmap="gray", vmin=0, vmax=200)
        panels[2].imshow(np.where(valid, truth, np.nan), cmap="Blues", vmin=0, vmax=1)
        panels[3].imshow(score, cmap="viridis", vmin=0, vmax=1)
        panels[4].imshow(confusion, cmap=ListedColormap(colors), vmin=0, vmax=4)
        for ax, name in zip(panels, ("Pre-event RGB", "Post-event SAR", "Official label 1", "RF score", "RF errors")):
            ax.set_title(f"{sid}  {name}", fontsize=9)
            ax.set_axis_off()
    fig.legend(handles=[Patch(facecolor=c, label=l) for c, l in zip(colors, labels)],
               loc="lower center", bbox_to_anchor=(0.5, -0.03), ncol=5)
    fig.savefig(output / "validation_predictions.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--samples", nargs="+")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    m = keyed_csv(a.manifest)
    gallery(m, a.run, a.output)
    with (a.run / "per_tile_metrics.csv").open(newline="", encoding="utf-8") as f:
        val = sorted((r for r in csv.DictReader(f) if r["split"] == "val" and r["model"] == "rf"),
                     key=lambda r: float(r["signed_error_m2"]))
    picks = a.samples or [val[0]["sample_id"], val[len(val) // 2]["sample_id"], val[-1]["sample_id"]]
    error_panel(m, a.run, a.output, picks)
