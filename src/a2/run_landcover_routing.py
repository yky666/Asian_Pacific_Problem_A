"""Validate atlas-guided and learned land-cover routing for A2 flood labels."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import joblib
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.windows import Window, from_bounds
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import confusion_matrix

from check_matched_missed_area import compare_at_target, evaluate_scores, load_units
from replay_team_rf import load
from run_validation_ablation import digest, keyed_csv, read_csv, write_csv
from water_evidence import predictors


SEEDS = (42, 17, 73)
CLASSES = {0: "no coverage", 10: "tree cover", 20: "shrubland", 30: "grassland",
           40: "cropland", 50: "built-up", 60: "bare or sparse vegetation", 70: "snow and ice",
           80: "permanent water bodies", 90: "herbaceous wetland", 95: "mangroves",
           100: "moss and lichen"}
LABELS = list(CLASSES)
FOUR_GROUP_NAMES = {0: "unassigned", 10: "wood and grass cover", 40: "cropland",
                    50: "built-up", 80: "water and wetlands"}
FOUR_GROUP_CODES = {10: 10, 20: 10, 30: 10, 40: 40, 50: 50, 80: 80, 90: 80}


def remap_atlas(atlas, mapping):
    lookup = np.zeros(256, dtype="uint8")
    for original, grouped in mapping.items():
        lookup[original] = grouped
    return lookup[atlas]


def four_group_map(atlas, split_wetlands=False):
    mapping = {**FOUR_GROUP_CODES, 90: 90} if split_wetlands else FOUR_GROUP_CODES
    return remap_atlas(atlas, mapping)


def taxonomy_definition(path, name):
    spec = json.loads(path.read_bytes())[name]
    flattened = [code for codes in spec.values() for code in codes]
    if any(not codes for codes in spec.values()) or not set(flattened).issubset(LABELS[1:]) or len(set(flattened)) != len(flattened):
        raise ValueError(f"Invalid or overlapping WorldCover classes: {name}")
    return ({0: "unassigned", **{codes[0]: label for label, codes in spec.items()}},
            {code: codes[0] for codes in spec.values() for code in codes})


def align_atlas(profile, tile_sources):
    transform, crs = profile["transform"], profile["crs"]
    shape = profile["height"], profile["width"]
    bounds = rasterio.transform.array_bounds(*shape, transform)
    atlas = np.zeros(shape, dtype="uint8")
    for source in tile_sources:
        if source.crs != crs:
            raise ValueError("Expected WorldCover and label grid CRS EPSG:4326")
        sr = source.bounds
        left, bottom, right, top = max(sr.left, bounds[0]), max(sr.bottom, bounds[1]), min(sr.right, bounds[2]), min(sr.top, bounds[3])
        if left >= right or bottom >= top:
            continue
        window = from_bounds(left, bottom, right, top, source.transform)
        c0, r0 = (int(np.floor(v)) for v in (window.col_off, window.row_off))
        c1 = min(source.width, int(np.ceil(window.col_off + window.width)))
        r1 = min(source.height, int(np.ceil(window.row_off + window.height)))
        win = Window(c0, r0, c1 - c0, r1 - r0)
        subset = source.read(1, window=win)
        dest = np.zeros(shape, dtype="uint8")
        reproject(subset, dest, src_crs=source.crs, src_transform=source.window_transform(win), src_nodata=0,
                  dst_crs=crs, dst_transform=transform, dst_nodata=0, resampling=Resampling.nearest)
        atlas[dest != 0] = dest[dest != 0]
    if not np.isin(atlas, LABELS).all():
        raise ValueError("Unexpected WorldCover codes")
    return atlas


def flood_model(x, y, class_weight, random_state=None):
    return HistGradientBoostingClassifier(max_iter=40, max_leaf_nodes=15, min_samples_leaf=100,
                                          early_stopping=False, class_weight=class_weight,
                                          random_state=random_state).fit(x, y)


def augment(x, classes, labels=LABELS):
    return np.column_stack((x, np.equal(classes[:, None], labels)))


def summarize_ground_counts(counts, parts, c, y, split, sid, valid, labels):
    for code in labels:
        mask = (c == code) & valid
        if mask.any():
            counts[split, code] += [int(mask.sum()), int((y & mask).sum())]
            parts[split, code].add(sid)


def run(audit, split_path, cases_path, reference, roi_path, archive, atlas_paths, output, four_groups=False,
        split_wetlands=False, save_scores=False, taxonomy=None):
    archived = json.loads(archive.read_bytes())
    if digest(split_path) != archived["split_sha256"]:
        raise ValueError("Split hash mismatch")
    split = keyed_csv(split_path)
    manifest = keyed_csv(audit / "manifest.csv")
    metadata = {str(r["sample_id"]): r for r in map(json.loads, (audit / "raster_metadata.jsonl").read_text().splitlines())}
    train = sorted(sid for sid, row in split.items() if row["split"] == "train")
    cases = {r["sample_id"]: r for r in read_csv(cases_path)}
    if set(cases) != {sid for sid, row in split.items() if row["split"] == "val"}:
        raise ValueError("Cases must match validated split")
    units, rf = load_units(manifest, cases, reference)
    rois = [r for r in read_csv(roi_path) if r["landcover_proxy"] == "apparent_open_water"]
    target = evaluate_scores("rf65", rf, .65, units, cases, rois)[0]["fn_m2"]
    positive_weights = np.concatenate([area[y & valid] for y, valid, area in units.values()])
    output.mkdir(parents=True, exist_ok=False)
    rnd = {s: np.random.default_rng(s) for s in SEEDS}
    samples = {s: [] for s in SEEDS}
    validation = {}
    names = FOUR_GROUP_NAMES if four_groups else CLASSES
    mapping = FOUR_GROUP_CODES if four_groups else None
    if split_wetlands:
        names = {**names, 80: CLASSES[80], 90: CLASSES[90]}
        mapping = {**FOUR_GROUP_CODES, 90: 90}
    if taxonomy:
        names, mapping = taxonomy_definition(*taxonomy)
    labels = list(names)
    counts = {(part, c): np.zeros(2, dtype="int64") for part in ("train", "val") for c in labels}
    parts = {k: set() for k in counts}
    with ExitStack() as stack:
        atlas_files = [stack.enter_context(rasterio.open(p)) for p in atlas_paths]
        for sid in [*train, *units]:
            x, y, valid, _, profile = load(manifest[sid], metadata[sid])
            native = align_atlas(profile, atlas_files)
            c = remap_atlas(native, mapping) if mapping else native
            rgb_features = predictors(x[3:6], valid)
            is_train = split[sid]["split"] == "train"
            summarize_ground_counts(counts, parts, c, y, "train" if is_train else "val", sid, valid, labels)
            if is_train:
                positions = np.flatnonzero(valid)
                for seed, rng in rnd.items():
                    take = rng.choice(positions, min(len(positions), 2000), replace=False)
                    samples[seed].append((x.reshape(6, -1)[:, take].T.copy(), y.ravel()[take],
                                          c.ravel()[take], rgb_features.reshape(-1, 9)[take]))
            else:
                if not np.array_equal(y, units[sid][0]) or not np.array_equal(valid, units[sid][1]):
                    raise ValueError(f"Validation mask mismatch for {sid}")
                validation[sid] = x[:, valid].T.copy(), c[valid], rgb_features[valid], native[valid]
    write_csv(output / "class_support.csv", [{"split": part, "code": c, "class": names[c],
              "tiles": len(parts[part, c]), "pixels": int(n), "label1_pixels": int(p)}
              for (part, c), (n, p) in counts.items()])
    print(f"Aligned WorldCover for {len(train)} train and {len(units)} validation tiles", flush=True)
    reports, groups, stage1_rows, experts_rows = [], [], [], []
    for seed in SEEDS:
        x, y, atlas, spectrum = [np.concatenate(v) for v in zip(*samples.pop(seed))]
        class_weight = {0: float(len(y) / (2 * (~y).sum())), 1: float(len(y) / (2 * y.sum()))}
        stage1_train = (atlas > 0) & (np.arange(len(atlas)) % 5 == 0)
        stage1 = RandomForestClassifier(n_estimators=60, max_depth=17, min_samples_leaf=16,
                                        n_jobs=6, random_state=seed).fit(spectrum[stage1_train], atlas[stage1_train])
        pooled = flood_model(x, y, class_weight, random_state=seed)
        conditioned = flood_model(augment(x, atlas, labels), y, class_weight, random_state=seed)
        experts = {}
        for code in labels[1:]:
            part = atlas == code
            pos, neg = int((part & y).sum()), int((part & ~y).sum())
            if pos + neg >= 10000 and min(pos, neg) >= 500:
                experts[code] = flood_model(x[part], y[part], class_weight, random_state=seed)
            experts_rows.append({"seed": seed, "code": code, "class": names[code], "train_positive": pos,
                                 "train_negative": neg, "trained_expert": code in experts})
        joblib.dump({"pooled": pooled, "atlas_feature": conditioned, "stage1": stage1, "experts": experts},
                    output / f"seed_{seed}.joblib", compress=3)
        fm = {k: {} for k in ("pooled", "atlas_feature", "atlas_experts", "rgb_stage1_experts", "rgb_stage1_soft")}
        cm = np.zeros((len(labels), len(labels)), dtype="int64")
        for sid, (feat, c, rgb, _) in validation.items():
            _, valid, _ = units[sid]
            class_probs = stage1.predict_proba(rgb)
            pred_c = stage1.classes_[class_probs.argmax(axis=1)]
            cm += confusion_matrix(c[c != 0], pred_c[c != 0], labels=labels)
            baseline = pooled.predict_proba(feat)[:, 1].astype("float32")
            scores = {"pooled": baseline, "atlas_feature": conditioned.predict_proba(augment(feat, c, labels))[:, 1]}
            soft = baseline.astype("float64")
            for name, map_ in (("atlas_experts", c), ("rgb_stage1_experts", pred_c)):
                scores[name] = baseline.copy()
                for code, predictor in experts.items():
                    mask = map_ == code
                    if mask.any():
                        scores[name][mask] = predictor.predict_proba(feat[mask])[:, 1]
            for column, code in enumerate(stage1.classes_):
                if code in experts:
                    active = class_probs[:, column] > 0
                    score = experts[code].predict_proba(feat[active])[:, 1] if active.any() else []
                    soft[active] += class_probs[active, column] * (np.asarray(score) - baseline[active])
            scores["rgb_stage1_soft"] = soft.clip(0, 1)
            for name, score in scores.items():
                dest = np.full(valid.shape, np.nan, dtype="float32")
                dest[valid] = score
                fm[name][sid] = dest
        for i, actual in enumerate(labels):
            for j, predict in enumerate(labels):
                if cm[i, j]:
                    stage1_rows.append({"seed": seed, "reference_wc_code": actual, "predicted_code": predict,
                                        "pixels": int(cm[i, j])})
        for name, maps in fm.items():
            result = compare_at_target(name, maps, units, cases, rois, positive_weights, target)
            for row in result:
                reports.append({"seed": seed, **row})
            cutoff = result[0]["threshold"]
            per_class = {c: np.zeros(5, dtype="float64") for c in LABELS}
            for sid, (y_true, valid, cell_area) in units.items():
                p = maps[sid][valid] > cutoff
                y_real, a = y_true[valid], cell_area[valid]
                for code in LABELS:
                    use = validation[sid][3] == code
                    fp, fn = use & p & ~y_real, use & ~p & y_real
                    per_class[code] += [int((use & y_real).sum()), int((use & ~y_real).sum()),
                                        a[fp].sum(), a[fn].sum(), int((use & p & y_real).sum())]
            for code, (pos, neg, fp, fn, tp) in per_class.items():
                groups.append({"seed": seed, "arm": name, "code": code, "class": CLASSES[code],
                               "label1_pixels": int(pos), "label0_pixels": int(neg), "fp_m2": fp, "fn_m2": fn,
                               "tp_pixels": int(tp)})
            if mapping or save_scores:
                np.save(output / f"seed_{seed}_{name}_val_scores.npy", np.stack([maps[sid] for sid in units]))
        print(f"Seed {seed}: stage 1 agreement {np.trace(cm)/cm.sum():.3%}; experts {list(experts)}", flush=True)
    write_csv(output / "matched_metrics.csv", reports)
    write_csv(output / "errors_by_atlas_class.csv", groups)
    write_csv(output / "stage1_validation_confusion.csv", stage1_rows)
    write_csv(output / "experts_support.csv", experts_rows)
    (output / "run.json").write_text(json.dumps({
        "status": "COMPLETED", "scope": "validation only", "candidate_test_read": False, "seeds": SEEDS,
        "split_sha256": digest(split_path), "target_fn_m2": target, "class_codes": names,
        "worldcover_grouping": mapping,
        "unmapped_atlas_policy": "Route to the shared model for atlas experts" if mapping else None,
        "rgb_stage1_policy": "Trained only on pixels in the selected classes" if mapping else None,
        "taxonomy_id": taxonomy[1] if taxonomy else None,
        "taxonomy_sha256": digest(taxonomy[0]) if taxonomy else None,
        "hgb_random_state": "fixed to each experiment seed",
        "atlas": {str(p): digest(p) for p in atlas_paths}, "asset_doc": "https://esa-worldcover.org/en/data-access",
        "training_tiles": len(train), "validation_tiles": len(units), "classes_source": "ESA WorldCover 2021 v200",
        "phase1_weak_reference": "WorldCover historical map, not local contemporaneous GT",
        "code_sha256": digest(Path(__file__)),
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("audit", "split", "cases", "reference", "rois", "archive", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument("atlas", type=Path, nargs="+")
    p.add_argument("--four-groups", action="store_true")
    p.add_argument("--split-wetlands", action="store_true")
    p.add_argument("--save-validation-scores", action="store_true")
    p.add_argument("--taxonomy-config", type=Path)
    p.add_argument("--taxonomy")
    a = p.parse_args()
    if a.split_wetlands and not a.four_groups:
        p.error("--split-wetlands requires --four-groups")
    if bool(a.taxonomy_config) != bool(a.taxonomy) or (a.taxonomy and a.four_groups):
        p.error("--taxonomy-config and --taxonomy are used together, without --four-groups")
    run(a.audit, a.split, a.cases, a.reference, a.rois, a.archive, a.atlas, a.output, a.four_groups,
        a.split_wetlands, a.save_validation_scores,
        (a.taxonomy_config, a.taxonomy) if a.taxonomy else None)
