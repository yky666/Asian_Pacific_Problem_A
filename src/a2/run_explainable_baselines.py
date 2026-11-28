"""Fit transparent baselines on candidate A and score only matching validation blocks."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from check_matched_missed_area import compare_at_target, evaluate_scores, load_units
from replay_team_rf import FEATURES, load
from run_validation_ablation import digest, keyed_csv, read_csv, write_csv


SEEDS = (42, 17, 73)
CAP = 2000
EXTRA = "pre_event_water_score"


def load_features(sid, manifest, metadata, prior, units):
    x, y, valid, _, _ = load(manifest[sid], metadata[sid])
    if units is not None:
        ref_y, ref_valid, _ = units[sid]
        if not np.array_equal(y, ref_y) or not np.array_equal(valid, ref_valid):
            raise ValueError(f"A1 reference grid/mask differs for {sid}")
    score = np.load(prior / f"{sid}.npy", mmap_mode="r", allow_pickle=False)[0]
    if score.shape != y.shape or not np.isfinite(score[valid]).all():
        raise ValueError(f"Invalid frozen prior for {sid}")
    return np.concatenate((x, score[None])), y, valid


def diagnostic_tree(model, names, path):
    path.write_text(export_text(model, feature_names=list(names), show_weights=True, decimals=5), encoding="utf-8")
    leaves = model.tree_.children_left == -1
    values = model.tree_.value[leaves, 0, :]
    return [(int(node), int(count), float(prob)) for node, count, prob in
            zip(np.flatnonzero(leaves), model.tree_.n_node_samples[leaves], values[:, 1] / values.sum(1), strict=True)]


def fit_model(name, seed, x, y):
    if name == "logit":
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1, class_weight="balanced", max_iter=300))
    elif name == "tree":
        model = DecisionTreeClassifier(max_depth=4, min_samples_leaf=5000, class_weight="balanced", random_state=seed)
    else:
        model = make_pipeline(SplineTransformer(n_knots=6, degree=2, extrapolation="constant", sparse_output=True),
                              LogisticRegression(C=1, class_weight="balanced", max_iter=300))
    model.fit(x, y)
    if name == "gam" and model["logisticregression"].n_iter_[0] >= 300:
        raise ValueError("GAM optimizer did not converge")
    return model


def gam_curves(model, x, names):
    q01, middle, q99 = np.quantile(x, (.01, .50, .99), axis=0)
    base = float(model.decision_function(middle[None, :])[0])
    for col, name in enumerate(names):
        values = np.linspace(q01[col], q99[col], 81)
        grid = np.tile(middle, (len(values), 1))
        grid[:, col] = values
        for raw, effect in zip(values, model.decision_function(grid) - base, strict=True):
            yield {"feature": name, "raw_feature_value": float(raw), "training_median": float(middle[col]),
                   "logit_change_from_training_median": float(effect)}


def run(audit, split_path, cases_path, reference, rois_path, prior, previous, cnn, output, gam_only=False):
    manifest_path = audit / "manifest.csv"
    split = keyed_csv(split_path)
    manifest = keyed_csv(manifest_path)
    archived = json.loads(previous.read_bytes())
    if digest(split_path) != archived["split_sha256"]:
        raise ValueError("Previously audited split differs")
    cached_prior = json.loads((prior / "complete.json").read_bytes())
    train_ids = sorted(sid for sid, row in split.items() if row["split"] == "train")
    cases = {r["sample_id"]: r for r in read_csv(cases_path)}
    val_ids = sorted(sid for sid, row in split.items() if row["split"] == "val")
    if set(cases) != set(val_ids) or any(r["split"] != "val" for r in cases.values()):
        raise ValueError("Only the frozen validation split is supported")
    metadata = {str(r["sample_id"]): r for r in map(json.loads, (audit / "raster_metadata.jsonl").read_text(
        encoding="utf-8").splitlines())}
    rois = [r for r in read_csv(rois_path) if r["landcover_proxy"] == "apparent_open_water"]
    units, rf = load_units(manifest, cases, reference)
    target = evaluate_scores("rf65", rf, .65, units, cases, rois)[0]["fn_m2"]
    weights = np.concatenate([area[y & valid] for y, valid, area in units.values()])
    rngs = {seed: np.random.default_rng(seed) for seed in SEEDS}
    samples = {seed: ([], []) for seed in SEEDS}
    for sid in train_ids:
        x, y, valid = load_features(sid, manifest, metadata, prior, None)
        positions = np.flatnonzero(valid)
        flat = x.reshape(len(FEATURES) + 1, -1)
        for seed, rng in rngs.items():
            take = rng.choice(positions, min(CAP, len(positions)), replace=False)
            xs, ys = samples[seed]
            xs.append(flat[:, take].T)
            ys.append(y.ravel()[take])
    val = {}
    for sid in val_ids:
        x, _, valid = load_features(sid, manifest, metadata, prior, units)
        val[sid] = x[:, valid].T.copy()
    print(f"Prepared {len(train_ids)} training blocks, {len(val_ids)} validation blocks", flush=True)
    output.mkdir(parents=True, exist_ok=False)
    results, coefficients, leaves, sampling, curves = [], [], [], [], []
    for seed in SEEDS:
        xs, ys = samples.pop(seed)
        x, y = np.concatenate(xs), np.concatenate(ys)
        sampling.append({"seed": seed, "total_pixels": len(y), "positive_pixels": int(y.sum())})
        for use_prior, names in ((False, FEATURES), (True, (*FEATURES, EXTRA))):
            width = len(names)
            for family in (("gam",) if gam_only else ("logit", "tree")):
                arm = family + ("_prior" if use_prior else "_a1")
                tag = f"{arm}_seed_{seed}"
                model = fit_model(family, seed, x[:, :width], y)
                joblib.dump(model, output / f"{tag}.joblib", compress=3)
                if family == "logit":
                    scaler, lr = model["standardscaler"], model["logisticregression"]
                    coefficients.extend({"seed": seed, "arm": arm, "feature": name, "weight": float(beta),
                                         "mean_train": float(mean), "std_train": float(std),
                                         "intercept": float(lr.intercept_[0])}
                                        for name, beta, mean, std in zip(names, lr.coef_[0], scaler.mean_,
                                                                        scaler.scale_, strict=True))
                elif family == "tree":
                    leaves.extend({"seed": seed, "arm": arm, "node_id": node, "train_pixels": count,
                                   "weighted_class1_score": prob}
                                  for node, count, prob in diagnostic_tree(model, names, output / f"{tag}_rules.txt"))
                else:
                    curves.extend({"seed": seed, "arm": arm, **row}
                                  for row in gam_curves(model, x[:, :width], names))
                scores = {}
                for sid, (_, valid, _) in units.items():
                    surface = np.full(valid.shape, np.nan, dtype="float32")
                    surface[valid] = model.predict_proba(val[sid][:, :width])[:, 1]
                    scores[sid] = surface
                report = compare_at_target(arm, scores, units, cases, rois, weights, target)
                gap = (report[0]["fn_m2"] - target) / target
                results.extend({"seed": seed, **row, "match_relative_gap": gap,
                                "within_0p5_percent": abs(gap) <= .005} for row in report)
                print(f"{tag}: FN gap {gap:+.3%}", flush=True)
                if seed == 42:
                    np.savez_compressed(output / f"{tag}_val_scores.npz", **scores)
    baseline_rows = evaluate_scores("a1_rf65", rf, .65, units, cases, rois)
    cnn_rows = [r for r in read_csv(cnn) if r["arm"] == "w1"]
    if not cnn_rows or abs(float(next(r for r in cnn_rows if r["group"] == "all_val")["fn_m2"]) / target - 1) > .005:
        raise ValueError("Missing comparable W1 record")
    write_csv(output / "per_seed_metrics.csv", results)
    write_csv(output / "a1_rf65_metrics.csv", baseline_rows)
    write_csv(output / "a2_w1_archived_metrics.csv", cnn_rows)
    if gam_only:
        write_csv(output / "gam_feature_effects.csv", curves)
    else:
        write_csv(output / "logit_coefficients.csv", coefficients)
        write_csv(output / "tree_leaf_scores.csv", leaves)
    write_csv(output / "sampling.csv", sampling)
    (output / "run.json").write_text(json.dumps({
        "status": "COMPLETED", "seeds": SEEDS, "sample_cap_per_training_tile": CAP,
        "training_tiles": len(train_ids), "validation_tiles": len(val_ids), "candidate_test_read": False,
        "split_sha256": digest(split_path), "cases_sha256": digest(cases_path),
        "manifest_sha256": digest(manifest_path), "cnn_metrics_sha256": digest(cnn),
        "prior_completion_sha256": digest(prior / "complete.json"), "prior_scope": cached_prior,
        "code_sha256": digest(Path(__file__)), "sklearn": sklearn.__version__,
        "features": [*FEATURES, EXTRA], "target_global_fn_m2": target,
        "match_tolerance_relative": .005, "tree": {"max_depth": 4, "min_samples_leaf": 5000},
        "logit": {"C": 1, "max_iter": 300}, "class_weight": "balanced",
        "run_kind": "gam_only" if gam_only else "logit_and_tree",
        "gam": {"knots": 6, "degree": 2, "regularization": "L2", "extrapolation": "constant"},
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("audit", "split", "cases", "reference", "rois", "prior", "previous", "cnn", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--gam-only", action="store_true")
    args = parser.parse_args()
    run(args.audit, args.split, args.cases, args.reference, args.rois, args.prior, args.previous, args.cnn,
        args.output, args.gam_only)
