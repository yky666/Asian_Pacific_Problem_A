"""Summarize fixed RGB-interpreted validation ROIs against official flood labels."""

import argparse
import csv
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import rasterio

from replay_team_rf import cell_areas, keyed_csv, measure
from validation_views import optical


def write_csv(path, data):
    with path.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def analyze(manifest, split, config, run, out):
    with config.open(newline="", encoding="utf-8") as f:
        rois = list(csv.DictReader(f))
    out.mkdir(parents=True, exist_ok=False)
    records, by_tile, occupied = [], defaultdict(list), {}
    for roi in rois:
        sid = roi["sample_id"]
        if split[sid]["split"] != "val":
            raise ValueError(f"ROI not in validation: {sid}")
        r0, r1, c0, c1 = (int(roi[k]) for k in ("row_start", "row_end", "col_start", "col_end"))
        selection = np.s_[r0:r1, c0:c1]
        with rasterio.open(run / "val" / f"{sid}.tif") as pred, rasterio.open(manifest[sid]["label_path"]) as ref:
            if not (0 <= r0 < r1 <= ref.height and 0 <= c0 < c1 <= ref.width):
                raise ValueError(f"ROI out of bounds: {sid}")
            used = occupied.setdefault(sid, np.zeros(ref.shape, bool))
            if used[selection].any():
                raise ValueError(f"Overlapping ROIs: {sid}")
            used[selection] = True
            _, rf, lee, support = pred.read()
            valid = support[selection] == 1
            label = ref.read(1)[selection] == 1
            area = cell_areas(ref)[selection]
            by_tile[sid].append((r0, r1, c0, c1, roi["landcover_proxy"]))
            if not valid.any():
                raise ValueError(f"Empty valid ROI: {sid}")
            for name, estimate in (("lee", lee), ("rf", rf)):
                row = measure(sid, "val", name, estimate[selection] == 1, label, valid, area)
                row.update({k: v for k, v in roi.items() if k != "sample_id"})
                records.append(row)
    write_csv(out / "roi_metrics.csv", records)
    categories = sorted({r["landcover_proxy"] for r in records})
    groups = []
    for cls in categories:
        for model in ("lee", "rf"):
            subset = [r for r in records if r["landcover_proxy"] == cls and r["model"] == model]
            fp, fn, tp = (sum(r[k] for r in subset) for k in ("fp", "fn", "tp"))
            valid = sum(r["valid_px"] for r in subset)
            neg = valid - tp - fn
            groups.append(dict(landcover_proxy=cls, model=model, rois=len(subset), valid_px=valid,
                               official_label1_px=tp + fn, fp_px=fp, fn_px=fn,
                               fp_rate_reference_negative=fp / neg if neg else None,
                               fn_rate_reference_positive=fn / (tp + fn) if tp + fn else None,
                               fp_m2=sum(r["fp_m2"] for r in subset), fn_m2=sum(r["fn_m2"] for r in subset),
                               signed_error_m2=sum(r["signed_error_m2"] for r in subset)))
    write_csv(out / "landcover_metrics.csv", groups)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    ticks = np.arange(len(categories))
    for ax, field, title in zip(axes, ("fp_m2", "fn_m2"), ("False-positive area", "False-negative area")):
        for model, delta, color in (("lee", -0.18, "#d68e52"), ("rf", 0.18, "#397c90")):
            vals = [r[field] / 10000 for r in groups if r["model"] == model]
            ax.bar(ticks + delta, vals, width=0.36, color=color, label=model.upper())
        ax.set_xticks(ticks, [s.replace("_", "\n") for s in categories], fontsize=8)
        ax.set(ylabel="hectares", title=title)
        ax.legend()
    fig.suptitle("A1 validation diagnostic · RGB interpreted regions only")
    fig.savefig(out / "landcover_errors.png", dpi=160)
    plt.close(fig)
    colors = dict(zip(categories, ["#ffad55", "#ff72a1", "#f4ed81", "#60f6be"]))
    fig, axes = plt.subplots((len(by_tile) + 3) // 4, 4, figsize=(12, 8.5), layout="constrained")
    for ax, (sid, boxes) in zip(axes.flat, by_tile.items()):
        ax.imshow(optical(sid, manifest))
        for r0, r1, c0, c1, cls in boxes:
            ax.add_patch(Rectangle((c0 - 0.5, r0 - 0.5), c1-c0, r1-r0, fill=False,
                                   edgecolor=colors[cls], linewidth=1.8))
        ax.set_title(sid)
        ax.set_axis_off()
    for ax in list(axes.flat)[len(by_tile):]:
        ax.set_axis_off()
    fig.legend(handles=[Rectangle((0, 0), 1, 1, fc=color, label=cls.replace("_", " "))
                       for cls, color in colors.items()], loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=4)
    fig.suptitle("Validation regions interpreted from the pre-event RGB imagery")
    fig.savefig(out / "landcover_rois.png", dpi=125, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "split", "rois", "reference", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    analyze(keyed_csv(a.manifest), keyed_csv(a.split), a.rois, a.reference, a.output)
