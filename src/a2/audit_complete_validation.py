"""Rebuild full A2 validation comparisons across the archived runs and classifiers."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
from pathlib import Path

import joblib
import numpy as np
import rasterio

from check_matched_missed_area import load_units, matched_threshold
from replay_team_rf import load
from run_environment_ablation import ALL, environment, feature_matrix, open_environment
from run_landcover_routing import CLASSES, SEEDS, align_atlas, augment
from run_validation_ablation import digest, keyed_csv, measure, read_csv, write_csv
from water_evidence import predictors


def guarded_divide(n, d):
    return n / d if d else None


def grade(ratio, thresholds):
    return int(np.searchsorted(thresholds, ratio, side="right") + 1) if ratio > 0 else 0


def matched(scores, units, positive_areas, target):
    positive_scores = np.concatenate([scores[sid][y & v] for sid, (y, v, _) in units.items()])
    return [matched_threshold(positive_scores, positive_areas, x * target) for x in (1.0, .95, 1.05)]


def array_scores(path, units):
    arrays = np.load(path, allow_pickle=False, mmap_mode="r")
    if arrays.shape != (len(units), 256, 256):
        raise ValueError(f"Unexpected validation array shape: {path}")
    return {sid: np.where(v, x, np.nan) for (sid, (_, v, _)), x in zip(units.items(), arrays, strict=True)}


def to_grids(valid_scores, units):
    result = {}
    for sid, (_, valid, _) in units.items():
        s = np.full(valid.shape, np.nan, dtype="float32")
        s[valid] = valid_scores[sid]
        result[sid] = s
    return result


def cached_inputs(runs, audit, prepared, raw, atlas, units, manifest):
    meta = {str(r["sample_id"]): r for r in map(json.loads, (audit / "raster_metadata.jsonl").read_text().splitlines())}
    result = {}
    with ExitStack() as stack:
        covers = [stack.enter_context(rasterio.open(path)) for path in sorted(atlas.glob("*N27*_Map.tif"))]
        groups = open_environment(stack, raw, prepared, "attachment")
        for sid, (truth, valid, _) in units.items():
            x, y, support, _, profile = load(manifest[sid], meta[sid])
            if not np.array_equal(y, truth) or not np.array_equal(valid, support):
                raise ValueError(f"Validation input does not match the official grid: {sid}")
            cover = align_atlas(profile, covers)
            env = environment(profile, groups)
            water = np.load(runs / "a2_research_water_cache_v1" / f"{sid}.npy", allow_pickle=False)[0]
            result[sid] = (feature_matrix(x, cover, env, valid), cover[valid],
                           predictors(x[3:6], valid)[valid], water[valid])
    return result


def model_curves(runs, inputs, units):
    for study in ("a2_explainable_baselines_v1", "a2_explainable_gam_v1"):
        folder = runs / study
        for path in sorted(folder.glob("*.joblib")):
            arm, seed = path.stem.split("_seed_")
            model = joblib.load(path)
            values = {sid: model.predict_proba(np.column_stack((m[:, :6], water)) if arm.endswith("_prior")
                                                else m[:, :6])[:, 1] for sid, (m, _, _, water) in inputs.items()}
            yield study, arm, int(seed), to_grids(values, units), str(path)
    for study in ("a2_environment_ablation_v1", "a2_environment_followup_v1"):
        for path in sorted((runs / study).glob("*.joblib")):
            seed, arm = path.stem.split("_", 1)
            record = joblib.load(path)
            cols = [ALL.index(name) for name in record["features"]]
            values = {sid: record["model"].predict_proba(m[:, cols])[:, 1] for sid, (m, _, _, _) in inputs.items()}
            yield study, arm, int(seed), to_grids(values, units), str(path)
    study = "a2_landcover_routing_v1"
    for seed in SEEDS:
        path = runs / study / f"seed_{seed}.joblib"
        fitted = joblib.load(path)
        members = ("pooled", "atlas_feature", "atlas_experts", "rgb_stage1_experts", "rgb_stage1_soft")
        maps = {name: {} for name in members}
        for sid, (matrix, atlas, rgb, _) in inputs.items():
            x = matrix[:, :6]
            baseline = fitted["pooled"].predict_proba(x)[:, 1].astype("float32")
            probability = fitted["stage1"].predict_proba(rgb)
            codes = fitted["stage1"].classes_
            pred_class = codes[probability.argmax(axis=1)]
            direct = baseline.copy()
            hard = baseline.copy()
            soft = baseline.astype("float64")
            for col, code in enumerate(codes):
                if code not in fitted["experts"]:
                    continue
                active = (probability[:, col] > 0) | (atlas == code)
                value = baseline.astype("float64")
                if active.any():
                    value[active] = fitted["experts"][code].predict_proba(x[active])[:, 1]
                direct[atlas == code] = value[atlas == code]
                hard[pred_class == code] = value[pred_class == code]
                soft += probability[:, col] * (value - baseline)
            for name, score in zip(members, (baseline, fitted["atlas_feature"].predict_proba(augment(x, atlas))[:, 1],
                                             direct, hard, soft.clip(0, 1)), strict=True):
                maps[name][sid] = score
        for member, values in maps.items():
            yield study, member, seed, to_grids(values, units), str(path)


def archived_curves(runs, units):
    for path in sorted((runs / "a1_validation_study_v1").glob("*_val_scores.npz")):
        with np.load(path, allow_pickle=False) as f:
            if set(f.files) != set(units):
                raise ValueError(f"Archived score IDs differ: {path}")
            yield path.parent.name, path.name.removesuffix("_val_scores.npz"), 42, {sid: f[sid] for sid in units}, str(path)
    for study in ("a2_ai_research_v1", "a2_weight_validation_v1", "a2_dark_water_v1_fit"):
        for path in sorted((runs / study).rglob("*_val_scores.npy")):
            parts = path.relative_to(runs / study).parts
            seed = int(parts[0].removeprefix("seed_")) if parts[0].startswith("seed_") else 42
            arm = "_".join([*parts[1:-1], path.name.removesuffix("_val_scores.npy")])
            yield study, arm, seed, array_scores(path, units), str(path)


def summarize(rows):
    fp, fn, tp = (sum(r[k] for r in rows) for k in ("fp", "fn", "tp"))
    ref = sum(r["label_m2"] for r in rows)
    signed = sum(r["signed_error_m2"] for r in rows)
    relatives = [r["relative_absolute_error"] for r in rows if r["relative_absolute_error"] is not None]
    graded = [r for r in rows if r["grade_reference"] is not None]
    eligible = len(graded)
    return {"tiles": len(rows), "label1_m2": ref, "prediction_m2": ref + signed,
            "mean_absolute_area_error_m2": float(np.mean([r["absolute_error_m2"] for r in rows])),
            "rmse_area_m2": float(np.sqrt(np.mean([r["signed_error_m2"] ** 2 for r in rows]))),
            "median_absolute_area_error_m2": float(np.median([r["absolute_error_m2"] for r in rows])),
            "mean_relative_absolute_error_nonzero": float(np.mean(relatives)) if relatives else None,
            "weighted_relative_absolute_error": guarded_divide(sum(r["absolute_error_m2"] for r in rows), ref),
            "signed_relative_area_bias": guarded_divide(signed, ref),
            "iou": guarded_divide(tp, tp + fp + fn), "dice": guarded_divide(2 * tp, 2 * tp + fp + fn),
            "precision": guarded_divide(tp, tp + fp), "recall": guarded_divide(tp, tp + fn),
            "fp_m2": sum(r["fp_m2"] for r in rows), "fn_m2": sum(r["fn_m2"] for r in rows),
            "grade_eligible": eligible, "grade_exact": sum(r["grade_pred"] == r["grade_reference"] for r in graded),
            "grade_off_by_one": sum(abs(r["grade_pred"] - r["grade_reference"]) == 1 for r in graded),
            "grade_off_by_two_or_more": sum(abs(r["grade_pred"] - r["grade_reference"]) >= 2 for r in graded),
            "grade_sensitivity_cross": sum(r["grade_sensitivity_cross"] for r in graded),
            "grade_reference_coverage_cross": sum(r["grade_reference_coverage_cross"] for r in graded)}


def evaluate(study, arm, seed, scores, source, thresholds, units, groups, land_masks, bound, target):
    operating, low_cut, high_cut = thresholds
    common = {"study": study, "arm": arm, "seed": seed}
    rows, cm = [], np.zeros((5, 5), dtype=int)
    lc = {code: np.zeros(8, dtype="float64") for code in CLASSES}
    for sid, (truth, valid, area) in units.items():
        s = scores[sid]
        if s.shape != valid.shape or not np.array_equal(np.isfinite(s), valid):
            raise ValueError(f"Prediction has different validation coverage: {study}/{arm}/{sid}")
        pred = s > operating
        terms = measure(sid, "val", arm, pred, truth, valid, area)
        tot, avail = terms["tile_m2"], terms["valid_m2"]
        ratio = terms["prediction_m2"] / tot
        ref = terms["label_m2"] / tot
        missing = max(0., tot - avail)
        eligible = avail / tot >= .90
        gp, gr = (grade(ratio, bound), grade(ref, bound)) if eligible else (None, None)
        if eligible:
            cm[gr, gp] += 1
        lo = float(area[(s > high_cut) & valid].sum() / tot)
        hi = min(1.0, float((area[(s > low_cut) & valid].sum() + missing) / tot))
        y, p, a, c = truth[valid], pred[valid], area[valid], land_masks[sid]
        for code in np.unique(c):
            valid_class = c == code
            fp, fn, tp, tn = valid_class & ~y & p, valid_class & y & ~p, valid_class & y & p, valid_class & ~y & ~p
            lc[int(code)] += [fp.sum(), fn.sum(), tp.sum(), tn.sum(), a[fp].sum(), a[fn].sum(), a[tp].sum(), a[tn].sum()]
        rows.append({**common, **terms, "threshold": operating, "common_coverage": avail/tot,
                     "reference_fraction_total": ref, "predicted_fraction_total": ratio,
                     "percentage_point_error": (ratio - ref)*100, "grade_reference": gr, "grade_pred": gp,
                     "grade_sensitivity_low": grade(lo, bound), "grade_sensitivity_high": grade(hi, bound),
                     "grade_sensitivity_cross": grade(lo, bound) != grade(hi, bound),
                     "grade_reference_coverage_cross": grade(ref, bound) != grade(min(1., ref + missing/tot), bound),
                     "scenario_low_fraction_total": lo, "scenario_high_fraction_total": hi,
                     "grade1_to_2_area_m2": tot * bound[0], "grade2_to_3_area_m2": tot * bound[1],
                     "grade3_to_4_area_m2": tot * bound[2]})
    group_metrics = [{"group": g, **common, **summarize([r for r in rows if r["sample_id"] in ids])}
                     for g, ids in groups.items() if ids]
    gap = group_metrics[0]["fn_m2"] / target - 1
    metadata = {**common, "source": source, "threshold": operating, "sensitivity_low_score_cutoff": low_cut,
                "sensitivity_high_score_cutoff": high_cut, "matched_fn_gap_fraction": gap,
                "within_half_percent": abs(gap) <= .005}
    confusion = [{**common, "grade_reference": i, "grade_pred": j, "tiles": int(cm[i, j])}
                 for i in range(5) for j in range(5)]
    class_rows = []
    for code, (fp, fn, tp, tn, afp, afn, atp, atn) in lc.items():
        class_rows.append({**common, "code": code, "landcover": CLASSES[code], "class_valid_px": int(fp+fn+tp+tn),
                           "fp_m2": afp, "fn_m2": afn, "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
                           "fpr_area": guarded_divide(afp, afp + atn),
                           "fnr_area": guarded_divide(afn, afn + atp)})
    return rows, group_metrics, metadata, confusion, class_rows


def run(audit, split, cases_file, reference, runs, atlas, raw, prepared, output):
    manifest = keyed_csv(audit / "manifest.csv")
    cases = {r["sample_id"]: r for r in read_csv(cases_file)}
    ref_split = {r["sample_id"] for r in read_csv(split) if r["split"] == "val"}
    if set(cases) != ref_split or any(r["split"] != "val" for r in cases.values()):
        raise ValueError("Expected the same validation IDs as the spatial candidate")
    units, rf = load_units(manifest, cases, reference)
    positives = np.concatenate([a[y & v] for y, v, a in units.values()])
    target = sum(float(a[y & v & ~(rf[sid] > .65)].sum()) for sid, (y, v, a) in units.items())
    freeze = json.loads((runs / "a2_ai_research_v1/frozen_before_candidate_test.json").read_bytes())
    bound = freeze["grade_cutoffs_train_only"]
    tiles = sorted(cases, key=lambda sid: int(cases[sid]["absolute_area_error_rank"]))
    groups = {"all_val": set(tiles), **{f"a1_area_error_q{4-i}": set(p) for i, p in
              enumerate(np.array_split(tiles, 4))},
              "top10_fp_rf50": {sid for sid in tiles if int(cases[sid]["fp_rank"]) <= 10},
              "top10_fn_rf50": {sid for sid in tiles if int(cases[sid]["fn_rank"]) <= 10},
              "rf_ambiguity_top_quartile": set(sorted(tiles, key=lambda sid: np.mean(
                  np.abs(rf[sid][units[sid][1]] - .65) <= .05), reverse=True)[:34]),
              **{sid: {sid} for sid in ("1438", "1074", "1577")}}
    lee = {}
    for sid, (_, valid, _) in units.items():
        with rasterio.open(reference / f"{sid}.tif") as ds:
            lee[sid] = np.where(valid, ds.read(ds.descriptions.index("lee_label1") + 1), np.nan).astype("float32")
    cpu_inputs = cached_inputs(runs, audit, prepared, raw, atlas, units, manifest)
    land = {sid: v[1] for sid, v in cpu_inputs.items()}
    output.mkdir(parents=True, exist_ok=False)
    appendices = [[], [], [], [], []]

    def add(study, arm, seed, scores, source, fixed=None):
        cutoffs = matched(scores, units, positives, target)
        if fixed is not None:
            cutoffs[0] = fixed
            cutoffs[1], cutoffs[2] = min(fixed, cutoffs[1]), max(fixed, cutoffs[2])
            if arm == "lee50":
                cutoffs[1] = cutoffs[2] = fixed
        items = evaluate(study, arm, seed, scores, source, cutoffs, units, groups, land, bound, target)
        for i in (0, 1, 3, 4):
            appendices[i].extend(items[i])
        appendices[2].append(items[2])
        print(f"{study}/{arm}/{seed}: {len(items[0])} validation tiles", flush=True)

    for arm, score, cut in (("lee50", lee, .5), ("rf50", rf, .5), ("rf65", rf, .65)):
        add("a1_reference", arm, 42, score, str(reference), cut)
    for stream in (archived_curves(runs, units), model_curves(runs, cpu_inputs, units)):
        for row in stream:
            add(*row)
    for name, rows in zip(("per_tile.csv", "by_group.csv", "runs_manifest.csv", "grade_confusion.csv",
                           "by_landcover.csv"), appendices, strict=True):
        write_csv(output / name, rows)
    (output / "scope.json").write_text(json.dumps({
        "status": "COMPLETE", "runs": len(appendices[2]), "validation_tiles": len(units),
        "test_read": False, "target_fn_m2": target, "grade_bounds_training_only": bound,
        "grade_reference_training_tiles": freeze["train_grade_reference_tiles"],
        "grading_support_threshold": .9, "groups": {g: sorted(v) for g, v in groups.items()},
        "sensitivity": "Closest attainable thresholds for 95% and 105% of matched validation FN target; unknown area excluded/included",
        "split_sha256": digest(split), "code_sha256": digest(Path(__file__)),
    }, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("audit", "split", "cases", "reference", "runs", "atlas", "raw", "prepared", "output"):
        parser.add_argument(key, type=Path)
    a = parser.parse_args()
    run(a.audit, a.split, a.cases, a.reference, a.runs, a.atlas, a.raw, a.prepared, a.output)
