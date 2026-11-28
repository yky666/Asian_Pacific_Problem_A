"""Experimental A2 fusion, matched-FN evaluation, and tile-scale grade audit."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

import joblib
import numpy as np
import rasterio

from check_matched_missed_area import evaluate_scores, matched_threshold, read_csv
from run_validation_ablation import cell_areas, digest, keyed_csv, measure, metrics, write_csv
from replay_team_rf import on_label_grid, save, verify, write_and_check
from water_evidence import fit_water, water_inputs


ARMS = {"p0": (False, False, False), "p1": (True, False, False),
        "w1": (True, True, False), "area1": (True, False, True)}
EXPORT_NAMES = {"p0": "pixel_only", "p1": "water_evidence", "w1": "adaptive_weight", "area1": "tile_area_loss"}


def source_tile(row, cache=None):
    label_path = row["official_label_path"] if cache else row["label_path"]
    with rasterio.open(label_path) as label:
        if cache:
            with rasterio.open(cache / row["input_path"]) as ds, rasterio.open(cache / row["valid_path"]) as mask:
                x, valid = ds.read(), mask.read(1) == 1
        else:
            with rasterio.open(row["optical_path"]) as rgb, rasterio.open(row["sar_path"]) as sar:
                x1, v1 = on_label_grid(rgb, label, [1, 2, 3])
                x2, v2 = on_label_grid(sar, label, [1])
            x = np.concatenate((x1, x2))
            valid = v1 & v2 & (label.dataset_mask() != 0)
        area = cell_areas(label)
        if cache and row["split"] == "train":
            area = area.astype("float32")
        y = label.read(1) == 1
        profile = dict(driver="GTiff", width=label.width, height=label.height, crs=label.crs,
                       transform=label.transform, dtype="float32", nodata=np.nan, compress="deflate")
        if not valid.any() or not np.isfinite(x[:, valid]).all():
            raise ValueError(f"No valid data or invalid DN in {row['sample_id']}")
    return np.where(valid, x, 0).astype("float32"), y, valid, area, profile


def pack(items, prior, cached_priors=None):
    stack = []
    for sid, (dn, y, mask, area, _) in items.items():
        water = (np.load(cached_priors / f"{sid}.npy", allow_pickle=False)
                 if cached_priors else water_inputs(prior, dn[:3], mask))
        if water.shape != (3, *mask.shape) or not np.isfinite(water).all() or water.min() < 0 or water.max() > 1:
            raise ValueError(f"Invalid pre-event water evidence for {sid}")
        stack.append(np.concatenate((dn / 255.0, water, mask[None].astype("float32"))))
    return np.stack(stack)


def load_scores(path, items):
    values = np.load(path, allow_pickle=False)
    if values.shape != (len(items), 256, 256) or not np.isfinite(values).all():
        raise ValueError(f"Unexpected model scores in {path}")
    return {sid: np.where(unit[2], pred, np.nan) for (sid, unit), pred in zip(items.items(), values)}


def grade_units(items, pred, cutoff, bounds, coverage_limit, delta, split):
    result = []
    for sid, (_, y, valid, a, _) in items.items():
        total, seen = float(a.sum()), float(a[valid].sum())
        area = float(a[(pred[sid] > cutoff) & valid].sum())
        truth = float(a[y & valid].sum())
        lo = float(a[(pred[sid] > cutoff + delta) & valid].sum()) / total
        hi = min(1.0, (float(a[(pred[sid] > cutoff - delta) & valid].sum()) + total - seen) / total)

        def grade(ratio):
            return 0 if ratio <= 0 else int(np.searchsorted(bounds, ratio, side="right")) + 1

        coverage = seen / total
        result.append(dict(sample_id=sid, split=split, total_m2=total, common_m2=seen, coverage=coverage,
                           label1_m2=truth, predicted_m2=area, predicted_fraction_of_total=area / total,
                           grade_pred=grade(area / total) if coverage >= coverage_limit else None,
                           grade_reference=grade(truth / total) if coverage >= coverage_limit else None,
                           sensitivity_low_fraction=lo, sensitivity_high_fraction=hi,
                           sensitivity_low_grade=grade(lo), sensitivity_high_grade=grade(hi),
                           grade_crosses_under_sensitivity=grade(lo) != grade(hi)))
    return result


def export_validation(pred, items, cutoff, folder):
    folder.mkdir(parents=True, exist_ok=False)
    for sid, (_, _, valid, _, profile) in items.items():
        prob = pred[sid]
        pixel = np.where(valid, prob > cutoff, np.nan)
        values = np.stack((prob, pixel, valid)).astype("float32")
        write_and_check(folder / f"{sid}.tif", profile, values,
                        ("rf_score", "rf_label1", "common_valid"),
                        {"source": "A2 AI-assisted exploratory comparison", "split": "val"})


def run(cache, audit, split_path, cases_path, rois, prior_rois, config, output, comparison_root, prior_cache, gpu_python):
    cfg = json.loads(config.read_bytes())
    split = keyed_csv(split_path)
    cache_rows = keyed_csv(cache / "manifest.csv")
    cache_qc = json.loads((cache / "qc.json").read_bytes())
    if digest(split_path) != cache_qc["split_sha256"] or digest(cache / "manifest.csv") != cache_qc["output_manifest_sha256"]:
        raise ValueError("A2 cache and split provenance disagree")
    manifest_path = audit / "manifest.csv"
    manifest = keyed_csv(manifest_path)
    if digest(manifest_path) != cache_qc["audit_manifest_sha256"] or verify(manifest_path, split_path, 2000)["violations"]:
        raise ValueError("Official data or spatial checks differ")
    if set(cache_rows) != {sid for sid, r in split.items() if r["split"] in ("train", "val")}:
        raise ValueError("Cache membership differs from candidate train/val")
    cases = {row["sample_id"]: row for row in read_csv(cases_path)}
    sample_rois = [r for r in read_csv(rois) if r["landcover_proxy"] == "apparent_open_water"]
    if set(cases) != {i for i, r in split.items() if r["split"] == "val"}:
        raise ValueError("Validation cases do not match split")
    output.mkdir(parents=True, exist_ok=False)
    status = dict(status="RUNNING", started_at_utc=datetime.now(timezone.utc).isoformat(),
                  split_sha256=digest(split_path), code_sha256=digest(__file__),
                  candidate_split_locked=False, config_sha256=digest(config),
                  prior_roi_sha256=digest(prior_rois),
                  cache_manifest_sha256=cache_qc["output_manifest_sha256"],
                  ai_role="AI-assisted architecture, implementation and execution; research comparison",
                  label_semantics="UNKNOWN")
    save(output / "run.json", status)
    save(output / "config.json", cfg)
    train = {i: source_tile(cache_rows[i], cache) for i in sorted(cache_rows) if split[i]["split"] == "train"}
    validation = {i: source_tile(cache_rows[i], cache) for i in sorted(cache_rows) if split[i]["split"] == "val"}
    if prior_cache:
        previous = json.loads((prior_cache / "complete.json").read_bytes())
        prior_file = prior_cache / "water_evidence.joblib"
        if (previous["status"] != "COMPLETE" or previous["tiles"] != len(cache_rows)
                or previous["manifest_sha256"] != digest(cache / "manifest.csv")
                or previous["roi_sha256"] != digest(prior_rois)
                or previous["model_sha256"] != digest(prior_file)):
            raise ValueError("Pre-event water cache provenance mismatch")
        prior = joblib.load(prior_file)
        checks = json.loads((prior_cache / "rois.json").read_bytes())
    else:
        prior, checks = fit_water({i: (u[0][:3], u[2]) for i, u in train.items()}, prior_rois, cfg["seed"])
    write_csv(output / "training_water_rois.csv", checks)
    joblib.dump(prior, output / "water_evidence.joblib", compress=3)
    tensors = output / "tensors"
    tensors.mkdir()
    np.save(tensors / "train_x.npy", pack(train, prior, prior_cache))
    np.save(tensors / "val_x.npy", pack(validation, prior, prior_cache))
    for key, index in (("train_y", 1), ("train_valid", 2), ("train_area", 3)):
        np.save(tensors / f"{key}.npy", np.stack([u[index] for u in train.values()]).astype("float32"))
    worker = Path(__file__).resolve().with_name("research_torch.py")
    status["cuda_worker_sha256"] = digest(worker)
    save(output / "run.json", status)
    print(f"Loaded and built priors for {len(train)} train and {len(validation)} val tiles", flush=True)
    subprocess.run([gpu_python, str(worker), "fit", str(tensors), str(output), str(config)], check=True)
    gpu_results = json.loads((output / "torch_environment.json").read_bytes())
    decisions, items_metrics = {}, []
    val_units = {sid: u[1:4] for sid, u in validation.items()}
    positive_value_weights = np.concatenate([a[t & v] for t, v, a in val_units.values()])
    for arm in cfg["arm_order"]:
        use_water, adaptive, area_loss = ARMS[arm]
        model_path = output / f"{arm}.pt"
        val_score = load_scores(output / f"{arm}_val_scores.npy", validation)
        positive = np.concatenate([val_score[sid][t & v] for sid, (t, v, _) in val_units.items()])
        cutoff = matched_threshold(positive, positive_value_weights, cfg["matched_validation_fn_m2"])
        report = evaluate_scores(arm, val_score, cutoff, val_units, cases, sample_rois)
        items_metrics.extend(report)
        decisions[arm] = dict(threshold=cutoff, checkpoint_sha256=digest(model_path),
                              uses_water=use_water, adaptive_weight=adaptive, area_loss=area_loss,
                              val={r["group"]: r for r in report})
        export_validation(val_score, validation, cutoff, comparison_root / EXPORT_NAMES[arm] / "val")
        save(output / "validation_progress.json", decisions)
        print(f"{arm} validation export complete", flush=True)
    write_csv(output / "training_history.csv", gpu_results["history"])
    write_csv(output / "validation_matched_fn.csv", items_metrics)
    train_ratios = [float(a[t & v].sum() / a.sum()) for _, t, v, a, _ in train.values()
                    if t[v].any() and a[v].sum() / a.sum() >= cfg["minimum_grade_coverage"]]
    grade_bounds = np.quantile(train_ratios, cfg["grade_quantiles"]).tolist()
    good = [name for name, d in decisions.items()
            if d["val"]["top10_fn_rf50"]["fn_m2"] <= cfg["baseline_high_fn_m2"]]
    selected = min(good, key=lambda name: decisions[name]["val"]["all_val"]["mean_absolute_area_error_m2"]) if good else None
    grade_arm = selected or "p0"
    save(output / "frozen_before_candidate_test.json", {
        "thresholds": {arm: item["threshold"] for arm, item in decisions.items()},
        "selected_under_high_fn_guard": selected, "grade_example_arm": grade_arm,
        "grade_cutoffs_train_only": grade_bounds, "train_grade_reference_tiles": len(train_ratios),
        "pixel_positive_weight": gpu_results["pixel_positive_weight"], "device": gpu_results["device"],
        "prior_sha256": digest(output / "water_evidence.joblib"),
        "scores_target": cfg["matched_validation_fn_m2"],
    })
    test = {i: source_tile(manifest[i]) for i in sorted(split) if split[i]["split"] == "test"}
    np.save(tensors / "test_x.npy", pack(test, prior))
    subprocess.run([gpu_python, str(worker), "test", str(tensors), str(output), str(config)], check=True)
    grade_rows = []
    test_tiles = []
    for arm, decision in decisions.items():
        prediction = load_scores(output / f"{arm}_test_scores.npy", test)
        cutoff = decision["threshold"]
        for sid, (_, truth, support, area, _) in test.items():
            test_tiles.append(measure(sid, "test", arm, prediction[sid] > cutoff, truth, support, area))
        if arm == grade_arm:
            grade_rows = grade_units(test, prediction, cutoff, grade_bounds, cfg["minimum_grade_coverage"],
                                    cfg["threshold_sensitivity_delta"], "test")
    tests = [{"arm": arm, **metrics([r for r in test_tiles if r["model"] == arm])} for arm in decisions]
    write_csv(output / "candidate_test_metrics.csv", tests)
    write_csv(output / "candidate_test_per_tile.csv", test_tiles)
    write_csv(output / "candidate_test_grades.csv", grade_rows)
    graded = [row for row in grade_rows if row["grade_pred"] is not None]
    grade_qc = {"graded": len(graded), "low_coverage": len(grade_rows) - len(graded),
                "matches_reference_grade": sum(r["grade_pred"] == r["grade_reference"] for r in graded),
                "sensitivity_can_cross_grade": sum(r["grade_crosses_under_sensitivity"] for r in graded)}
    status.update(status="COMPLETED", completed_at_utc=datetime.now(timezone.utc).isoformat(),
                  device=gpu_results["device"], torch_version=gpu_results["torch_version"],
                  train_tiles=len(train), validation_tiles=len(validation),
                  candidate_test_tiles=len(test), selected_under_high_fn_guard=selected, grade_qc=grade_qc)
    save(output / "run.json", status)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "audit", "split", "cases", "rois", "prior_rois", "config", "output", "comparison_root"):
        p.add_argument(name, type=Path)
    p.add_argument("--prior-cache", type=Path)
    p.add_argument("--gpu-python", default=sys.executable)
    a = p.parse_args()
    run(a.cache, a.audit, a.split, a.cases, a.rois, a.prior_rois, a.config, a.output, a.comparison_root,
        a.prior_cache, a.gpu_python)
