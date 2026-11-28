"""Compare existing validation score outputs at matched global missed area."""

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio

from run_validation_ablation import cell_areas, digest, keyed_csv, measure, metrics, read_csv, verify, write_csv


def matched_threshold(scores, weights, target):
    order = np.argsort(scores)
    sorted_scores, sorted_weights = scores[order], weights[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(sorted_scores) - 1]
    missed = np.r_[0.0, np.cumsum(sorted_weights)[ends]]
    thresholds = np.r_[np.nextafter(sorted_scores[0], np.float32(-np.inf)), sorted_scores[ends]]
    ii = np.argmin(np.abs(missed - target))
    return float(thresholds[ii])


def load_units(manifest, cases, reference):
    units = {}
    reference_scores = {}
    for sid in sorted(cases):
        with rasterio.open(manifest[sid]["label_path"]) as truth, rasterio.open(reference / f"{sid}.tif") as pred:
            if (truth.crs, truth.transform, truth.shape) != (pred.crs, pred.transform, pred.shape):
                raise ValueError(f"Different reference grid: {sid}")
            y, area = truth.read(1) == 1, cell_areas(truth)
            score, _, _, mask = pred.read()
            valid = mask == 1
            if (valid & (truth.dataset_mask() == 0)).any():
                raise ValueError(f"Reference includes invalid official labels: {sid}")
            units[sid] = y, valid, area
            reference_scores[sid] = score
    return units, reference_scores


def evaluate_scores(name, scores, threshold, units, cases, rois):
    per_tile = []
    per_roi = []
    for sid, (y, valid, area) in units.items():
        values = scores[sid]
        if values.shape != y.shape or not np.isfinite(values[valid]).all() or not np.isnan(values[~valid]).all():
            raise ValueError(f"Invalid score coverage: {name}/{sid}")
        p = values > threshold
        per_tile.append(measure(sid, "val", name, p, y, valid, area))
        for roi in rois:
            if roi["sample_id"] == sid:
                r0, r1, c0, c1 = (int(roi[k]) for k in ("row_start", "row_end", "col_start", "col_end"))
                window = np.s_[r0:r1, c0:c1]
                per_roi.append(measure(sid, "val", name, p[window], y[window], valid[window], area[window]))
    groups = {"all_val": per_tile, "apparent_water_rois": per_roi,
              "top10_fp_rf50": [r for r in per_tile if int(cases[r["sample_id"]]["fp_rank"]) <= 10],
              "top10_fn_rf50": [r for r in per_tile if int(cases[r["sample_id"]]["fn_rank"]) <= 10],
              **{sid: [r for r in per_tile if r["sample_id"] == sid] for sid in ("1438", "1074", "1577")}}
    return [{"arm": name, "threshold": threshold, "group": group, **metrics(rows)} for group, rows in groups.items()]


def compare_at_target(name, values, units, cases, rois, positive_weights, target):
    positive_scores = np.concatenate([values[sid][y & valid] for sid, (y, valid, _) in units.items()])
    if not np.isfinite(positive_scores).all():
        raise ValueError(f"Invalid score on official positives: {name}")
    cutoff = matched_threshold(positive_scores, positive_weights, target)
    return evaluate_scores(name, values, cutoff, units, cases, rois)


def run(manifest_path, cases_path, reference, study, roi_path, output, candidates):
    manifest = keyed_csv(manifest_path)
    cases = {row["sample_id"]: row for row in read_csv(cases_path)}
    if set(cases) != {p.stem for p in reference.glob("*.tif")} or any(r["split"] != "val" for r in cases.values()):
        raise ValueError("Validation cases and baseline raster IDs differ")
    rois = [r for r in read_csv(roi_path) if r["landcover_proxy"] == "apparent_open_water"]
    units, rf = load_units(manifest, cases, reference)
    scores_hashes, candidate_hashes = {}, {}
    score_rows = evaluate_scores("full_2000_rf65", rf, 0.65, units, cases, rois)
    target = score_rows[0]["fn_m2"]
    positive_weights = np.concatenate([area[y & valid] for y, valid, area in units.values()])
    for name in ("sar_2000", "lee_rgb_2000", "full_4000", "full_8000"):
        path = study / f"{name}_val_scores.npz"
        scores_hashes[name] = digest(path)
        with np.load(path, allow_pickle=False) as zipped:
            if set(zipped.files) != set(cases):
                raise ValueError(f"Different validation IDs: {name}")
            values = {sid: zipped[sid] for sid in units}
        score_rows.extend(compare_at_target(name, values, units, cases, rois, positive_weights, target))
    for arg in candidates:
        name, separator, folder = arg.partition("=")
        if not separator or not name or not folder or name in scores_hashes or name in candidate_hashes or name == "full_2000_rf65":
            raise ValueError("Use a distinct NAME=VALIDATION_TIFF_DIRECTORY for each candidate")
        location = Path(folder)
        verify(cases_path, reference, location)
        values, candidate_hashes[name] = {}, {}
        for sid in units:
            tile = location / f"{sid}.tif"
            candidate_hashes[name][sid] = digest(tile)
            with rasterio.open(tile) as ds:
                values[sid] = ds.read(ds.descriptions.index("rf_score") + 1)
        score_rows.extend(compare_at_target(name, values, units, cases, rois, positive_weights, target))
    for row in score_rows:
        row["matched_all_val_target_fn_m2"] = target
        row["all_val_fn_difference_pct"] = ((row["fn_m2"] / target - 1) * 100
                                             if row["group"] == "all_val" else None)
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "matched_fn_metrics.csv", score_rows)
    (output / "scope.json").write_text(json.dumps({
        "source_study": study.name, "source_reference": reference.parent.name,
        "validation_tiles": len(cases), "cases_sha256": digest(cases_path), "roi_sha256": digest(roi_path),
        "archived_score_hashes": scores_hashes, "candidate_score_file_hashes": candidate_hashes, "target_fn_m2": target,
        "threshold_selection": "Closest attainable validation FN area; tied scores kept together",
        "scope": "Exploratory validation score comparisons only; no test scoring",
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "cases", "reference", "study", "rois", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--candidate", action="append", default=[], metavar="NAME=VAL_DIR")
    a = p.parse_args()
    run(a.manifest, a.cases, a.reference, a.study, a.rois, a.output, a.candidate)
