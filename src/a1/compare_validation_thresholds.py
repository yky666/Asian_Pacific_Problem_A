"""Measure the FP/FN trade-off of two fixed RF scores on A1 validation data."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import rasterio

from replay_team_rf import cell_areas, digest, keyed_csv, measure, on_label_grid
from validation_views import optical


THRESHOLDS = (0.50, 0.65)
COLORS = ["#f5f5f4", "#387a91", "#e7893d", "#a44977", "#363636"]


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path, data):
    with path.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def summary(records, group, threshold):
    tp, fp, fn = (sum(r[k] for r in records) for k in ("tp", "fp", "fn"))
    label = sum(r["label_m2"] for r in records)
    return dict(group=group, threshold=threshold, units=len(records),
                tp=tp, fp=fp, fn=fn, label_m2=label,
                fp_m2=sum(r["fp_m2"] for r in records), fn_m2=sum(r["fn_m2"] for r in records),
                mae_m2=float(np.mean([r["absolute_error_m2"] for r in records])),
                iou=tp / (tp + fp + fn) if tp + fp + fn else None,
                recall=tp / (tp + fn) if tp + fn else None,
                signed_relative_bias=sum(r["signed_error_m2"] for r in records) / label if label else None)


def plot_cases(cases, manifest, out):
    fig, axes = plt.subplots(len(cases), 5, figsize=(13, 2.6 * len(cases)),
                             squeeze=False, layout="constrained")
    for ax, (sid, score, y, valid, sar) in zip(axes, cases):
        ax[0].imshow(optical(sid, manifest))
        ax[1].imshow(sar, cmap="gray", vmin=0, vmax=200)
        ax[2].imshow(np.where(valid, y, np.nan), cmap="Blues", vmin=0, vmax=1)
        for panel, threshold in zip(ax[3:], THRESHOLDS):
            hit = score > threshold
            confusion = np.select([~valid, hit & y, hit & ~y, ~hit & y], [4, 1, 2, 3], default=0)
            panel.imshow(confusion, cmap=ListedColormap(COLORS), vmin=0, vmax=4)
        for panel, name in zip(ax, ("Pre-event RGB", "Post-event SAR", "Official label 1", "RF > 0.50", "RF > 0.65")):
            panel.set_title(f"{sid} · {name}", fontsize=9)
            panel.set_axis_off()
    fig.legend(handles=[Patch(facecolor=c, label=l) for c, l in
                       zip(COLORS, ("Correct negative", "True positive", "False positive", "False negative", "Invalid"))],
               loc="lower center", bbox_to_anchor=(0.5, -0.035), ncol=5)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def compare(manifest_path, run, case_file, roi_file, out):
    manifest = keyed_csv(manifest_path)
    cases = {r["sample_id"]: r for r in rows(case_file)}
    paths = {p.stem: p for p in (run / "val").glob("*.tif")}
    if cases.keys() != paths.keys() or any(r["split"] != "val" for r in cases.values()):
        raise ValueError("Expected all and only the reference validation tiles")
    roi_list = [r for r in rows(roi_file) if r["landcover_proxy"] == "apparent_open_water"]
    worst_fn = min(cases, key=lambda x: int(cases[x]["fn_rank"]))
    plot_ids = list(dict.fromkeys(("1438", "1074", worst_fn)))
    selected = {}
    tile_rows, roi_rows = [], []
    for sid, path in sorted(paths.items()):
        tile = manifest[sid]
        with rasterio.open(path) as p, rasterio.open(tile["label_path"]) as ref:
            score, fixed, _, mask = p.read()
            valid = mask == 1
            y, area = ref.read(1) == 1, cell_areas(ref)
            if (p.crs, p.transform, p.shape) != (ref.crs, ref.transform, ref.shape):
                raise ValueError(f"Grid mismatch for {sid}")
            if not np.array_equal(fixed[valid], score[valid] > THRESHOLDS[0]):
                raise ValueError(f"Stored RF mask differs for {sid}")
            for cutoff in THRESHOLDS:
                hit = score > cutoff
                row = measure(sid, "val", "rf", hit, y, valid, area)
                tile_rows.append({**row, "threshold": cutoff})
                for roi in roi_list:
                    if roi["sample_id"] != sid:
                        continue
                    xy = [int(roi[k]) for k in ("row_start", "row_end", "col_start", "col_end")]
                    r0, r1, c0, c1 = xy
                    if not (0 <= r0 < r1 <= ref.height and 0 <= c0 < c1 <= ref.width):
                        raise ValueError(f"ROI exceeds bounds for {sid}")
                    region = np.s_[r0:r1, c0:c1]
                    local = measure(sid, "val", "rf", hit[region], y[region], valid[region], area[region])
                    roi_rows.append({**local, "threshold": cutoff, "visual_basis": roi["visual_basis"]})
            if sid in plot_ids:
                with rasterio.open(tile["sar_path"]) as radar:
                    sar, _ = on_label_grid(radar, ref, (1,))
                selected[sid] = (sid, score, y, valid, sar[0])
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "per_tile.csv", tile_rows)
    write_csv(out / "water_roi.csv", roi_rows)
    groups = []
    for t in THRESHOLDS:
        rr = [r for r in tile_rows if r["threshold"] == t]
        subsets = {
            "validation_all": rr,
            "top10_baseline_fp": [r for r in rr if int(cases[r["sample_id"]]["fp_rank"]) <= 10],
            "top10_baseline_fn": [r for r in rr if int(cases[r["sample_id"]]["fn_rank"]) <= 10],
            "1438": [r for r in rr if r["sample_id"] == "1438"],
            "1074": [r for r in rr if r["sample_id"] == "1074"],
            "apparent_water_rois": [r for r in roi_rows if r["threshold"] == t],
        }
        groups.extend(summary(group, name, t) for name, group in subsets.items())
    write_csv(out / "threshold_comparison.csv", groups)
    (out / "scope.json").write_text(json.dumps({
        "source_run": run.name, "reference_cases_sha256": digest(case_file), "roi_sha256": digest(roi_file),
        "validation_tiles": len(paths), "thresholds": THRESHOLDS, "label_semantics": "UNKNOWN",
        "model_changed": False, "test_scored": False,
        "water_interpretation": "Prior RGB-selected ROIs; official label 1 is the scoring reference.",
    }, indent=2), encoding="utf-8")
    plot_cases([selected[s] for s in plot_ids], manifest, out / "threshold_errors.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "run", "case_file", "roi_file", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    compare(a.manifest, a.run, a.case_file, a.roi_file, a.output)
