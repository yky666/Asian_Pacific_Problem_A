"""Show the original RF threshold on validation-only prediction curves."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio

from replay_team_rf import RF_THRESHOLD, cell_areas, keyed_csv, measure


def plot(manifest_path, run, output):
    manifest = keyed_csv(manifest_path)
    thresholds = np.arange(0.15, 0.851, 0.05).round(2)
    summary = {t: [] for t in thresholds}
    for path in sorted((run / "val").glob("*.tif")):
        with rasterio.open(path) as pred, rasterio.open(manifest[path.stem]["label_path"]) as ref:
            score, _, _, valid = pred.read()
            label, area = ref.read(1) == 1, cell_areas(ref)
            for t in thresholds:
                summary[t].append(measure(path.stem, "val", "rf", score > t, label, valid == 1, area))
    rows = []
    for t, records in summary.items():
        tp, fp, fn = (sum(r[k] for r in records) for k in ("tp", "fp", "fn"))
        rows.append(dict(threshold=t, mae_km2=np.mean([r["absolute_error_m2"] for r in records]) / 1e6,
                         iou=tp / (tp + fp + fn)))
    output.mkdir(parents=True, exist_ok=False)
    with (output / "threshold_curve.csv").open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fig, ax = plt.subplots(figsize=(8.2, 4.5), layout="constrained")
    other = ax.twinx()
    ax.plot(thresholds, [r["mae_km2"] for r in rows], color="#bd5943", marker="o")
    other.plot(thresholds, [r["iou"] for r in rows], color="#337989", marker="s")
    ax.axvline(RF_THRESHOLD, color="#40464b", linestyle="--", label="Fixed in experiment")
    ax.set(xlabel="RF positive-class score threshold", ylabel="Tile area MAE (km²)")
    other.set_ylabel("Pooled IoU")
    ax.yaxis.label.set_color("#bd5943")
    other.yaxis.label.set_color("#337989")
    ax.legend(loc="upper right")
    ax.set_title("2,000-pixel RF · 136 validation tiles · exploratory curve")
    fig.savefig(output / "threshold_curve.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "run", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    plot(args.manifest, args.run, args.output)
