"""Score the A2 ablation arms when team prediction rasters are available."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "a1"))
from replay_team_rf import cell_areas, digest, keyed_csv, measure
from check_a2_validation_inputs import verify


ARMS = {
    "rf50": (None, 0.50),
    "rf65": (None, 0.65),
    "p0": ("pixel_only", None),
    "p1": ("water_evidence", None),
    "w1": ("adaptive_weight", None),
    "a1": ("tile_area_loss", None),
}
COMPARISONS = (("rf50", "rf65"), ("p0", "p1"), ("p1", "w1"), ("p1", "a1"))


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metrics(rows):
    tp, fp, fn = (sum(row[key] for row in rows) for key in ("tp", "fp", "fn"))
    fp_m2 = sum(row["fp_m2"] for row in rows)
    fn_m2 = sum(row["fn_m2"] for row in rows)
    return dict(units=len(rows), fp_m2=fp_m2, fn_m2=fn_m2, net_error_m2=fp_m2 - fn_m2,
                mean_absolute_area_error_m2=float(np.mean([row["absolute_error_m2"] for row in rows])),
                iou=tp / (tp + fp + fn) if tp + fp + fn else None,
                recall=tp / (tp + fn) if tp + fn else None)


def evaluate(manifest_path, cases_path, reference, predictions, roi_path, output):
    manifest = keyed_csv(manifest_path)
    cases = {r["sample_id"]: r for r in read_csv(cases_path)}
    rois = [r for r in read_csv(roi_path) if r["landcover_proxy"] == "apparent_open_water"]
    groups = {"all_validation": set(cases),
              "top10_fn_rf50": {sid for sid, r in cases.items() if int(r["fn_rank"]) <= 10},
              "top10_fp_rf50": {sid for sid, r in cases.items() if int(r["fp_rank"]) <= 10},
              **{sid: {sid} for sid in ("1438", "1074", "1577")}}
    completed = {}
    state = {}
    for arm, (folder, threshold) in ARMS.items():
        location = reference if folder is None else predictions / folder / "val"
        if folder is not None and not location.is_dir():
            state[arm] = dict(status="AWAITING_TEAM_PREDICTIONS", expected_path=str(location))
            continue
        qc = verify(cases_path, reference, location)
        state[arm] = dict(source=str(location), qc=qc, status="VERIFIED_VALIDATION_METRICS")
        completed[arm] = (location, threshold)
    output.mkdir(parents=True, exist_ok=False)
    per_tile, per_roi = [], []
    for sid in sorted(cases):
        with rasterio.open(manifest[sid]["label_path"]) as truth:
            y, label_support, area = truth.read(1) == 1, truth.dataset_mask() != 0, cell_areas(truth)
            grid = (truth.crs, truth.transform, truth.shape)
        for arm, (folder, cutoff) in completed.items():
            with rasterio.open(folder / f"{sid}.tif") as input:
                if (input.crs, input.transform, input.shape) != grid:
                    raise ValueError(f"{arm} lacks the official evaluation grid for {sid}")
                names = input.descriptions
                support = input.read(names.index("common_valid") + 1) == 1
                if np.any(support & ~label_support):
                    raise ValueError(f"Prediction support includes invalid reference pixels: {sid}")
                if cutoff is not None:
                    positive = input.read(names.index("rf_score") + 1) > cutoff
                else:
                    positive = input.read(names.index("rf_label1") + 1) == 1
            per_tile.append(measure(sid, "val", arm, positive, y, support, area))
            for roi in rois:
                if roi["sample_id"] != sid:
                    continue
                a, b, c, d = (int(roi[key]) for key in ("row_start", "row_end", "col_start", "col_end"))
                index = np.s_[a:b, c:d]
                per_roi.append(measure(sid, "val", arm, positive[index], y[index], support[index], area[index]))
    write_csv(output / "per_tile.csv", per_tile)
    write_csv(output / "water_rois.csv", per_roi)
    reports = {}
    for arm in completed:
        p = [row for row in per_tile if row["model"] == arm]
        by_group = {g: metrics([row for row in p if row["sample_id"] in ids]) for g, ids in groups.items()}
        by_group["apparent_water_rois"] = metrics([row for row in per_roi if row["model"] == arm])
        reports[arm] = by_group
    write_csv(output / "group_metrics.csv", [{"arm": arm, "group": group, **record}
                                             for arm, subsets in reports.items() for group, record in subsets.items()])
    comparisons = []
    for base, changed in COMPARISONS:
        if not {base, changed}.issubset(reports):
            continue
        for group, initial in reports[base].items():
            new = reports[changed][group]
            comparisons.append({"baseline": base, "changed": changed, "group": group,
                                **{f"delta_{key}": new[key] - initial[key]
                                   for key in ("fp_m2", "fn_m2", "mean_absolute_area_error_m2")}})
    write_csv(output / "paired_changes.csv", comparisons)
    (output / "run_status.json").write_text(json.dumps({
        "cases_sha256": digest(cases_path), "manifest_sha256": digest(manifest_path),
        "roi_sha256": digest(roi_path), "ran": list(completed), "arms": state, "test_scored": False,
        "label_semantics": "UNKNOWN",
    }, indent=2), encoding="utf-8")
    print("Scored:", ", ".join(completed), "| pending predictions:", ", ".join(set(ARMS) - set(completed)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "cases", "reference", "predictions", "rois", "output"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    evaluate(a.manifest, a.cases, a.reference, a.predictions, a.rois, a.output)
