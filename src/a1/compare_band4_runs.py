"""Verify and illustrate the A1 optical-band-4 comparisons on the matched split."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import rasterio
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from validation_views import keyed_csv, optical, plt

MODELS = [
    ("RF RGB", "a1_candidate_A_corrected_rf_v1", "rf", 4),
    ("RF + band 4", "a1_candidate_A_rf_band4_v1", "rf", 4),
    ("CNN RGB", "a1_candidate_A_cnn_rgb_sar_v1", "cnn", 3),
    ("CNN + band 4", "a1_candidate_A_cnn_band4_v1", "cnn", 3),
]
COLORS = ["#f4f5f4", "#29788c", "#e7893d", "#ac4279", "#424549"]
LABELS = ["Correct negative", "Reference / true positive", "False positive", "False negative", "Invalid"]


def records(run, key, fold):
    filename = "per_tile_metrics.csv" if key == "rf" else f"{fold}_per_tile_metrics.csv"
    with (run / filename).open(newline="", encoding="utf-8") as stream:
        return {r["sample_id"]: r for r in csv.DictReader(stream) if r["split"] == fold and r["model"] == key}


def run(root, manifest, output):
    output.mkdir(parents=True, exist_ok=False)
    per_fold = {}
    summary = {}
    for fold in ("val", "test"):
        records_by_model = [records(root / name, key, fold) for _, name, key, _ in MODELS]
        if any(r.keys() != records_by_model[0].keys() for r in records_by_model):
            raise ValueError(f"Different {fold} tiles")
        totals = [{} for _ in MODELS]
        for sid in records_by_model[0]:
            masks = []
            for index, (_, name, _, support) in enumerate(MODELS):
                with rasterio.open(root / name / fold / f"{sid}.tif") as pred:
                    masks.append((pred.crs, pred.transform, pred.read(support) == 1))
                tile = records_by_model[index][sid]
                if int(tile["valid_px"]) != masks[index][2].sum():
                    raise ValueError(f"Invalid archived support for {name} {sid}")
                for field in ("label_m2", "fp_m2", "fn_m2", "absolute_error_m2", "tp", "fp", "fn"):
                    totals[index][field] = totals[index].get(field, 0) + float(tile[field])
            if any(a[:2] != masks[0][:2] or not np.array_equal(a[2], masks[0][2]) for a in masks[1:]):
                raise ValueError(f"Different grid or valid pixels for {fold} {sid}")
        result = {}
        for (label, name, key, _), values in zip(MODELS, totals, strict=True):
            data = json.loads((root / name / "summary.json").read_text(encoding="utf-8"))[fold][key]
            iou = values["tp"] / (values["tp"] + values["fp"] + values["fn"])
            mae = values["absolute_error_m2"] / len(records_by_model[0])
            if not np.isclose(iou, data["iou"]) or not np.isclose(mae, data["mae_per_tile_m2"]):
                raise ValueError(f"Summary fails readback for {fold} {name}")
            result[label] = {**data, "fp_m2": values["fp_m2"], "fn_m2": values["fn_m2"]}
        summary[fold] = result
        per_fold[fold] = records_by_model

    rf, _, _, cnn = per_fold["test"]
    gain = max(cnn, key=lambda sid: float(rf[sid]["absolute_error_m2"]) - float(cnn[sid]["absolute_error_m2"]))
    false_alarm = max((sid for sid in cnn if float(cnn[sid]["label_m2"]) == 0),
                      key=lambda sid: float(cnn[sid]["fp_m2"]))
    picks = [(gain, "Largest CNN area-error reduction vs. RF RGB"),
             (false_alarm, "Largest CNN false-positive area among zero-label tiles")]
    summary["illustrations"] = [{"sample_id": sid, "selection": reason,
                                 "test_errors_m2": {label: float(rows[sid]["absolute_error_m2"])
                                                    for (label, *_), rows in zip(MODELS, per_fold["test"])}}
                                for sid, reason in picks]
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    fig, axes = plt.subplots(2, 6, figsize=(12.7, 4.5))
    fig.subplots_adjust(left=.008, right=.992, top=.94, bottom=.105, wspace=.065, hspace=.17)
    cmap = ListedColormap(COLORS)
    for (sid, reason), panels in zip(picks, axes, strict=True):
        with rasterio.open(manifest[sid]["label_path"]) as reference:
            truth = reference.read(1) == 1
        panels[0].imshow(optical(sid, manifest))
        panels[0].set_title(f"Tile {sid} / pre-event RGB", fontsize=10)
        for index, (name, directory, _, support) in enumerate(MODELS):
            with rasterio.open(root / directory / "test" / f"{sid}.tif") as pred:
                valid = pred.read(support) == 1
                estimate = pred.read(2) == 1
            codes = np.select([~valid, estimate & truth, estimate & ~truth, ~estimate & truth],
                              [4, 1, 2, 3], default=0)
            panels[index + 2].imshow(codes, cmap=cmap, vmin=0, vmax=4, interpolation="nearest")
            panels[index + 2].set_title(name, fontsize=10)
        panels[1].imshow(np.select([~valid, truth], [4, 1], default=0),
                         cmap=cmap, vmin=0, vmax=4, interpolation="nearest")
        panels[1].set_title("Official label", fontsize=10)
        for panel in panels:
            panel.set_axis_off()
    fig.legend(handles=[Patch(facecolor=c, label=s) for c, s in zip(COLORS, LABELS, strict=True)],
               loc="lower center", bbox_to_anchor=(0.5, 0.008), ncol=5, fontsize=9, frameon=False)
    fig.savefig(output / "a1_cnn_rf_test_examples.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps({"holdout": summary["test"], "illustrations": summary["illustrations"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.runs, keyed_csv(args.manifest), args.out)

