"""Supplement the A2 extreme-grade support using training-pool-only geographic holdouts."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import joblib
import numpy as np
import rasterio
from rasterio.warp import transform_geom
from shapely import from_wkt
from shapely.geometry import mapping, shape
from shapely.strtree import STRtree
from sklearn.ensemble import RandomForestClassifier

from audit_complete_validation import grade
from check_matched_missed_area import matched_threshold
from replay_team_rf import PARAMETERS, load
from run_environment_ablation import ALL, DESIGN, environment, feature_matrix, open_environment
from run_landcover_routing import align_atlas, flood_model
from run_validation_ablation import digest, keyed_csv, write_csv


def spatial_fold(sids, geometries, group, membership, manifest):
    hold = [sid for sid in sids if membership[sid] == group]
    remaining = [sid for sid in sids if membership[sid] != group]
    tree = STRtree([geometries[s] for s in hold])
    duplicates = {k: {manifest[s][k] for s in hold} for k in ("optical_pixel_sha256", "sar_pixel_sha256")}
    fit = [s for s in remaining if len(tree.query(geometries[s], predicate="dwithin", distance=2000)) == 0
           and all(manifest[s][k] not in hashes for k, hashes in duplicates.items())]
    if not fit or not hold:
        raise ValueError(f"No qualified geographic fold: {group}")
    return fit, hold, len(remaining) - len(fit)


def run(audit, split_path, atlas, raw, prepared, output):
    split = keyed_csv(split_path)
    manifest = keyed_csv(audit / "manifest.csv")
    pool = sorted(sid for sid, row in split.items() if row["split"] == "train")
    membership = {sid: split[sid]["group_id"] for sid in pool}
    geography = {sid: shape(transform_geom("EPSG:4326", "EPSG:32650", mapping(from_wkt(
        manifest[sid]["union_footprint_wkt"])))) for sid in pool}
    metadata = {str(r["sample_id"]): r for r in map(json.loads, (audit / "raster_metadata.jsonl").read_text().splitlines())}
    folds = {g: spatial_fold(pool, geography, g, membership, manifest) for g in sorted(set(membership.values()))}
    with ExitStack() as stack:
        sources = [stack.enter_context(rasterio.open(p)) for p in sorted(atlas.glob("*N27*_Map.tif"))]
        env_groups = open_environment(stack, raw, prepared, "attachment")
        cases = {}
        for sid in pool:
            x, y, valid, area, grid = load(manifest[sid], metadata[sid])
            static = environment(grid, env_groups)
            cover = align_atlas(grid, sources)
            matrix = feature_matrix(x, cover, static, valid)
            cases[sid] = matrix, y[valid], area[valid], float(area.sum())
    print(f"Prepared {len(cases)} training-pool tiles across {len(folds)} geographic folds", flush=True)
    output.mkdir(parents=True, exist_ok=False)
    results, fold_records = [], []
    columns = {"a1_rf": list(range(6)), "a2_terrain_history": [ALL.index(n) for n in DESIGN["terrain_history"]]}
    for group, (fit, hold, removed) in folds.items():
        rng = np.random.default_rng(42)
        sampled = []
        ratios = []
        for sid in fit:
            x, y, a, total = cases[sid]
            pick = rng.choice(len(y), min(2000, len(y)), replace=False)
            sampled.append((x[pick], y[pick], a[pick]))
            if a.sum()/total >= .90 and y.any():
                ratios.append(float(a[y].sum()/total))
        bounds = np.quantile(ratios, [.25, .50, .75]).tolist()
        xx, yy, aa = [np.concatenate(r) for r in zip(*sampled, strict=True)]
        cw = {0: float(len(yy)/(2*(~yy).sum())), 1: float(len(yy)/(2*yy.sum()))}
        for name, cols in columns.items():
            if name == "a1_rf":
                model = RandomForestClassifier(**PARAMETERS, n_jobs=6).fit(xx[:, cols], yy)
            else:
                model = flood_model(xx[:, cols], yy, cw)
            score = model.predict_proba(xx[yy][:, cols])[:, 1].astype("float32")
            cutoff = matched_threshold(score, aa[yy], .35 * aa[yy].sum())
            weights = output / f"{group}_{name}.joblib"
            joblib.dump(model, weights, compress=3)
            for sid in hold:
                arr, y, a, full = cases[sid]
                pred = model.predict_proba(arr[:, cols])[:, 1].astype("float32") > cutoff
                ref, estimated = float(a[y].sum()), float(a[pred].sum())
                coverage = a.sum()/full
                results.append({"arm": name, "holdout_region": group, "sample_id": sid, "coverage": coverage,
                                "label1_m2": ref, "prediction_m2": estimated,
                                "absolute_area_error_m2": abs(ref-estimated),
                                "ref_grade": grade(ref/full, bounds) if coverage >= .90 else None,
                                "pred_grade": grade(estimated/full, bounds) if coverage >= .90 else None})
            fold_records.append({"holdout_region": group, "arm": name, "fit_tiles": len(fit),
                                 "holdout_tiles": len(hold), "excluded_by_buffer_or_duplicate": removed,
                                 "threshold": cutoff, "bound_1_to_2": bounds[0], "bound_2_to_3": bounds[1],
                                 "bound_3_to_4": bounds[2], "model_sha256": digest(weights)})
        print(f"Completed {group}: {len(fit)} fit, {len(hold)} held out, {removed} excluded", flush=True)
    write_csv(output / "per_tile.csv", results)
    write_csv(output / "folds.csv", fold_records)
    (output / "scope.json").write_text(json.dumps({
        "status": "COMPLETE", "training_pool_tiles": len(pool), "official_candidate_validation_read": False,
        "official_candidate_test_read": False, "split_sha256": digest(split_path), "group_ids": list(folds),
        "buffer_m": 2000, "target_calibration": "35% positive area missed on sampled fit data",
        "scope": "Supplemental internal transfer assessment; independent model and grade thresholds per held-out geography",
        "model_features": {name: [ALL[c] for c in cols] for name, cols in columns.items()},
    }, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("audit", "split", "atlas", "raw", "prepared", "output"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    run(a.audit, a.split, a.atlas, a.raw, a.prepared, a.output)
