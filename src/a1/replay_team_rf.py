"""Run the teammate's existing Lee and RF comparisons on audited A1 inputs."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys

import joblib
import numpy as np
from pyproj import Geod
import rasterio
import scipy
from scipy.ndimage import uniform_filter
import sklearn
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "quality_checks"))
from prepare_a1_shared_train import (OFFICIAL_ARCHIVE_SHA256, checked_path, digest, keyed_csv,
                                     on_label_grid, write_and_check)
from check_split import verify


FEATURES = ("lee_sar", "sar_mean_5", "sar_std_5", "red", "green", "blue")
THRESHOLDS = (50, 52, 54, 56, 58, 60, 62, 64)
RF_THRESHOLD = 0.5
SEED = 42
PARAMETERS = {"n_estimators": 100, "max_depth": 20, "class_weight": "balanced", "random_state": SEED}
GEOD = Geod(ellps="WGS84")


def local_mean(values, support, size):
    weight = uniform_filter(support.astype("float64"), size=size)
    total = uniform_filter(np.where(support, values, 0.0), size=size)
    return np.divide(total, weight, out=np.zeros_like(total), where=weight > 0)


def features(rgb, sar, support):
    sar = sar.astype("float64")
    mean = local_mean(sar, support, 7)
    variance = np.maximum(local_mean(sar ** 2, support, 7) - mean ** 2, 0)
    ci2 = variance / (mean ** 2 + 1e-9)
    weight = np.clip(1.0 - 1.0 / (ci2 + 1e-9), 0, 1)
    lee = mean + weight * (np.where(support, sar, mean) - mean)
    small_mean = local_mean(lee, support, 5)
    small_std = np.sqrt(np.maximum(local_mean(lee ** 2, support, 5) - small_mean ** 2, 0))
    return np.stack([lee, small_mean, small_std, *rgb]).astype("float32")


def cell_areas(label):
    tr = label.transform
    if tr.b or tr.d or label.crs.to_epsg() != 4326:
        raise ValueError("Expected official north-up geographic label grid")
    left, right = tr.c, tr.c + tr.a
    row_areas = []
    for row in range(label.height):
        top = tr.f + tr.e * row
        bottom = top + tr.e
        area, _ = GEOD.polygon_area_perimeter([left, right, right, left], [top, top, bottom, bottom])
        row_areas.append(abs(area))
    return np.broadcast_to(np.asarray(row_areas)[:, None], label.shape)


def load(row, metadata, *, include_band4=False):
    source = {role: checked_path(row, metadata, role) for role in ("optical", "sar", "label")}
    with rasterio.open(source["label"]) as ref, rasterio.open(source["optical"]) as opt, rasterio.open(source["sar"]) as sar:
        rgb, valid_rgb = on_label_grid(opt, ref, [1, 2, 3])
        radar, valid_sar = on_label_grid(sar, ref, [1])
        target = ref.read(1)
        valid = valid_rgb & valid_sar & (ref.dataset_mask() != 0)
        if not valid.any() or not np.isin(target[valid], (0, 1)).all():
            raise ValueError(f"Invalid official target or empty support: {row['sample_id']}")
        profile = dict(driver="GTiff", width=ref.width, height=ref.height, crs=ref.crs,
                       transform=ref.transform, dtype="float32", nodata=np.nan, compress="deflate")
        x = features(rgb, radar[0], valid_sar)
        if include_band4:
            band4, band4_valid = on_label_grid(opt, ref, [4])
            if not band4_valid[valid].all():
                raise ValueError(f"Missing band 4 on RF support: {row['sample_id']}")
            x = np.concatenate((x, band4))
        return x, target.astype(bool), valid, cell_areas(ref), profile


def measure(sample, split, model, prediction, label, valid, area):
    tp = valid & prediction & label
    fp = valid & prediction & ~label
    fn = valid & ~prediction & label
    label_m2 = float(area[valid & label].sum())
    fp_m2, fn_m2 = float(area[fp].sum()), float(area[fn].sum())
    return dict(sample_id=sample, split=split, model=model, valid_px=int(valid.sum()),
                valid_m2=float(area[valid].sum()), tile_m2=float(area.sum()), tp=int(tp.sum()),
                fp=int(fp.sum()), fn=int(fn.sum()), label_m2=label_m2,
                prediction_m2=label_m2 + fp_m2 - fn_m2, fp_m2=fp_m2, fn_m2=fn_m2,
                signed_error_m2=fp_m2 - fn_m2, absolute_error_m2=abs(fp_m2 - fn_m2),
                relative_absolute_error=abs(fp_m2 - fn_m2) / label_m2 if label_m2 else None)


def aggregate(rows):
    tp, fp, fn = (sum(r[key] for r in rows) for key in ("tp", "fp", "fn"))
    truth = sum(r["label_m2"] for r in rows)
    rel = [r["relative_absolute_error"] for r in rows if r["relative_absolute_error"] is not None]
    zero = [r for r in rows if r["label_m2"] == 0]
    return dict(tiles=len(rows), tp=tp, fp=fp, fn=fn, iou=tp / (tp + fp + fn),
                precision=tp / (tp + fp), recall=tp / (tp + fn),
                label_m2=truth, prediction_m2=sum(r["prediction_m2"] for r in rows),
                signed_relative_area_bias=sum(r["signed_error_m2"] for r in rows) / truth,
                mae_per_tile_m2=float(np.mean([r["absolute_error_m2"] for r in rows])),
                macro_absolute_relative_error_nonzero=float(np.mean(rel)),
                zero_positive_tiles=len(zero), fp_m2_on_zero_positive=sum(r["fp_m2"] for r in zero),
                common_coverage=sum(r["valid_m2"] for r in rows) / sum(r["tile_m2"] for r in rows))


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def run(audit, split_path, output, jobs, *, include_band4=False):
    feature_names = (*FEATURES, "optical_4_putative_nir") if include_band4 else FEATURES
    manifest_path = audit / "manifest.csv"
    if json.loads((audit / "attachment_audit.json").read_bytes())["archive_sha256"] != OFFICIAL_ARCHIVE_SHA256:
        raise ValueError("Expected official Attachment 1 audit")
    split = keyed_csv(split_path)
    manifest = keyed_csv(manifest_path)
    metadata = {str(r["sample_id"]): r for r in map(json.loads, (audit / "raster_metadata.jsonl").read_text(encoding="utf-8").splitlines())}
    if metadata.keys() != manifest.keys():
        raise ValueError("Audited metadata and manifest IDs differ")
    qc = verify(manifest_path, split_path, 2000)
    if qc["violations"]:
        raise ValueError("Candidate failed cross-set footprint/duplicate checks")
    ids_for = {s: sorted([i for i in split if split[i]["split"] == s], key=int)
               for s in ("train", "val", "test", "excluded")}
    output.mkdir(parents=True, exist_ok=False)
    save(output / "split_qc.json", qc)
    config = dict(status="RUNNING", started_at_utc=datetime.now(timezone.utc).isoformat(),
                  scope="Engineering replay of the teammate's RF and Lee recipe; candidate split",
                  official_archive_sha256=OFFICIAL_ARCHIVE_SHA256,
                  manifest_sha256=digest(manifest_path), split_sha256=digest(split_path),
                  code_sha256=digest(__file__), split_version=next(iter(split.values()))["split_version"],
                  split_sizes={s: len(ids) for s, ids in ids_for.items()},
                  rf_features=feature_names, rf_parameters=PARAMETERS, rf_threshold=RF_THRESHOLD,
                  sample_cap_per_train_tile=2000, workers=jobs, baseline_validation_candidates=THRESHOLDS,
                  labels="Official 0/1; semantics UNKNOWN", permanent_water_mask="none supplied",
                  area="WGS84 ellipsoidal cell areas, common valid domain, per-tile aggregation",
                  versions=dict(python=platform.python_version(), sklearn=sklearn.__version__,
                                numpy=np.__version__, scipy=scipy.__version__, rasterio=rasterio.__version__))
    save(output / "run.json", config)
    rng = np.random.default_rng(SEED)
    x_train, y_train = [], []
    for sid in ids_for["train"]:
        x, y, valid, _, _ = load(manifest[sid], metadata[sid], include_band4=include_band4)
        flat = np.flatnonzero(valid)
        sampled = rng.choice(flat, min(2000, len(flat)), replace=False)
        x_train.append(x.reshape(len(feature_names), -1)[:, sampled].T)
        y_train.append(y.ravel()[sampled])
    forest = RandomForestClassifier(**PARAMETERS, n_jobs=jobs)
    weights, target = np.concatenate(x_train), np.concatenate(y_train)
    print(f"RF fit begins: {len(target)} pixels on {len(x_train)} training tiles", flush=True)
    forest.fit(weights, target)
    model = output / ("rf_rgb_band4_sar.joblib" if include_band4 else "rf_rgb_sar.joblib")
    joblib.dump(forest, model, compress=3)
    print("RF fit completed", flush=True)
    baseline_areas = {t: [0.0, 0.0] for t in THRESHOLDS}
    for sid in ids_for["val"]:
        x, y, valid, area, _ = load(manifest[sid], metadata[sid])
        truth = float(area[y & valid].sum())
        for t, sums in baseline_areas.items():
            sums[0] += float(area[(x[0] < t) & valid].sum())
            sums[1] += truth
    baseline = min(THRESHOLDS, key=lambda t: abs(baseline_areas[t][0] / baseline_areas[t][1] - 1))
    save(output / "frozen_thresholds.json", {
        "lee_dn": baseline, "rf_probability": RF_THRESHOLD, "lee_val_areas_m2": baseline_areas,
        "rf_threshold_source": "Original rf_q1.py default class decision; no sweep",
    })
    print(f"Thresholds frozen before test: Lee={baseline} RF={RF_THRESHOLD}", flush=True)
    metrics = []
    for suffix in ("val", "test"):
        dest = output / suffix
        dest.mkdir()
        for sid in ids_for[suffix]:
            x, y, valid, area, profile = load(manifest[sid], metadata[sid], include_band4=include_band4)
            prob = np.full(y.shape, np.nan, dtype="float32")
            prob[valid] = forest.predict_proba(x[:, valid].T)[:, 1]
            pred_rf, pred_lee = prob > RF_THRESHOLD, x[0] < baseline
            for name, pred in (("lee", pred_lee), ("rf", pred_rf)):
                metrics.append(measure(sid, suffix, name, pred, y, valid, area))
            values = np.stack([prob, np.where(valid, pred_rf, np.nan),
                               np.where(valid, pred_lee, np.nan), valid]).astype("float32")
            write_and_check(dest / f"{sid}.tif", profile, values,
                            ("rf_score", "rf_label1", "lee_label1", "common_valid"),
                            {"sample_id": sid, "split": suffix, "label_semantics": "UNKNOWN"})
        print(f"Saved and read back {len(ids_for[suffix])} {suffix} predictions", flush=True)
    with (output / "per_tile_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    summary = {s: {m: aggregate([r for r in metrics if r["split"] == s and r["model"] == m])
                   for m in ("lee", "rf")} for s in ("val", "test")}
    save(output / "summary.json", summary)
    config.update(status="COMPLETED", model_sha256=digest(model), training_pixels=len(target),
                  completed_at_utc=datetime.now(timezone.utc).isoformat())
    save(output / "run.json", config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--include-band4", action="store_true",
                        help="Add the original fourth optical band while keeping the archived RF setup")
    args = parser.parse_args()
    run(args.audit, args.split, args.output, args.jobs, include_band4=args.include_band4)
