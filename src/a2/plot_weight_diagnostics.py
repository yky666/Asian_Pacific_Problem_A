"""Map prior channels and official-label errors for archived A2 validation cases."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import rasterio

from run_validation_ablation import cell_areas, keyed_csv, write_csv


CASES = ("1438", "1074", "1577")
ARMS = {"P0": "pixel_only", "P1": "water_evidence", "W1": "adaptive_weight"}
COLORS = ["none", "#22af63", "#ff8a17", "#cf43ff"]


def read_aligned(path, profile, bands):
    with rasterio.open(path) as data:
        if (data.crs, data.transform, data.shape) != profile:
            raise ValueError(f"Grid differs from official label: {path}")
        return data.read(bands)


def plot_case(sid, raw, cache, predictions, prior, output):
    with rasterio.open(raw["label_path"]) as official:
        profile = official.crs, official.transform, official.shape
        truth = official.read(1) == 1
        area = cell_areas(official)
    rgb = read_aligned(cache / "tiles" / f"{sid}_input_dn.tif", profile, [1, 2, 3])
    score, inside, edge = np.load(prior / f"{sid}.npy", allow_pickle=False)
    valid = None
    found = {}
    for name, folder in ARMS.items():
        path = predictions / folder / "val" / f"{sid}.tif"
        p, support = read_aligned(path, profile, [2, 3])
        if valid is None:
            valid = support == 1
        elif not np.array_equal(valid, support == 1):
            raise ValueError(f"Common support differs: {sid}/{name}")
        found[name] = p == 1
    if score.shape != truth.shape or not np.isfinite(score).all():
        raise ValueError(f"Invalid prior for {sid}")

    display = np.where(valid, rgb, 0) / 255.0
    figure, axes = plt.subplots(2, 4, figsize=(12, 6.9), layout="constrained")
    figure.suptitle(f"A2 validation tile {sid}   |   Archived equal-missed-area decisions", fontsize=15)
    axes[0, 0].imshow(display.transpose(1, 2, 0))
    axes[0, 0].set_title("Pre-event RGB")
    for ax, title, values in zip(axes[0, 1:], ("Water evidence", "Interior evidence", "Shoreline evidence"),
                                 (score, inside, edge)):
        layer = ax.imshow(np.ma.masked_where(~valid, values), vmin=0, vmax=1, cmap="viridis")
        ax.set_title(title)
    figure.colorbar(layer, ax=axes[0, 1:], shrink=.66, pad=.02, label="Uncalibrated evidence")
    axes[1, 0].imshow(display.transpose(1, 2, 0))
    axes[1, 0].imshow(np.ma.masked_where(~(truth & valid), truth), vmin=0, vmax=1,
                      cmap=ListedColormap(["none", "#22af63"]), alpha=.8)
    axes[1, 0].set_title("Official label 1")

    zones = {"interior": valid & (inside >= .7),
             "shoreline": valid & (inside < .7) & (edge >= .35),
             "other": valid & (inside < .7) & (edge < .35)}
    stats = []
    for ax, (name, positive) in zip(axes[1, 1:], found.items()):
        error = np.where(valid, np.where(truth, np.where(positive, 1, 3), np.where(positive, 2, 0)), 0)
        ax.imshow(display.transpose(1, 2, 0))
        ax.imshow(error, vmin=0, vmax=3, cmap=ListedColormap(COLORS), alpha=.88)
        ax.set_title(f"{name}   FP {area[error == 2].sum()/1e6:.3f}  |  FN {area[error == 3].sum()/1e6:.3f} km²",
                     fontsize=10)
        for zone, part in zones.items():
            baseline = found["P0"]
            stats.append(dict(sample_id=sid, arm=name, zone=zone, zone_area_m2=area[part].sum(),
                              fp_m2=area[part & (error == 2)].sum(), fn_m2=area[part & (error == 3)].sum(),
                              fp_added_vs_p0_m2=area[part & ~truth & positive & ~baseline].sum(),
                              fp_removed_vs_p0_m2=area[part & ~truth & baseline & ~positive].sum(),
                              fn_added_vs_p0_m2=area[part & truth & ~positive & baseline].sum(),
                              fn_removed_vs_p0_m2=area[part & truth & ~baseline & positive].sum()))
    for ax in axes.flat:
        ax.set_axis_off()
    figure.legend([Patch(color=c) for c in COLORS[1:]], ["True positive", "False positive", "False negative"],
                  loc="lower center", ncol=3, bbox_to_anchor=(.5, -.025), frameon=False)
    figure.savefig(output / f"{sid}_water_errors.png", dpi=165, bbox_inches="tight", pad_inches=.18)
    plt.close(figure)
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "cache", "predictions", "prior", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = keyed_csv(args.manifest)
    stats = [r for sid in CASES for r in plot_case(sid, rows[sid], args.cache, args.predictions,
                                                 args.prior, args.output)]
    write_csv(args.output / "archived_zone_errors.csv", stats)
