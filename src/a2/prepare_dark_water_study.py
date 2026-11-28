"""Freeze a train-only optical water classifier and build paired train/val tensors."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.ndimage import minimum_filter, uniform_filter
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight

from water_evidence import predictors


PHOTOMETRIC_GAINS = (1.0, .55, .78, 1.22)
ROI_SEED = 42


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def table(path):
    with path.open(newline="", encoding="utf-8-sig") as src:
        return list(csv.DictReader(src))


def save(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def dark_features(rgb, valid):
    base = predictors(rgb * 255, valid)
    light = rgb.mean(axis=0)
    lo, mid = np.quantile(light[valid], (.1, .65))
    robust = np.clip((light - lo) / max(mid - lo, .025), -1, 3)
    support = valid.astype("float32")
    context = []
    for size in (3, 15, 31):
        cover = np.maximum(uniform_filter(support, size), 1e-5)
        mean = uniform_filter(light, size) / cover
        std = np.sqrt(np.maximum(uniform_filter(light ** 2, size) / cover - mean ** 2, 0))
        context.extend((std, (light - mean) / (mean + .025)))
    red, green, blue = rgb
    return np.concatenate((base, np.stack([robust, red - blue, green - blue, *context], axis=-1)), axis=-1)


def roi_samples(train, rows):
    by_id = {}
    for r in rows:
        by_id.setdefault(r["sample_id"], []).append(r)
    rng = np.random.default_rng(ROI_SEED)
    samples, classes, log = [], [], []
    for sid, regions in by_id.items():
        if sid not in train:
            raise ValueError(f"Prior fitting would use a tile outside training: {sid}")
        data = train[sid]
        rgb, support = data[:3], data[7] == 1
        blocks = []
        for r in regions:
            a, b, c, d = [int(r[k]) for k in ("row_start", "row_end", "col_start", "col_end")]
            value = int(r["water_visible"])
            if not (0 <= a < b <= 256 and 0 <= c < d <= 256 and value in (0, 1)):
                raise ValueError(f"Invalid visual ROI: {r}")
            i, j = np.where(support[a:b, c:d])
            if not len(i):
                raise ValueError(f"Visual ROI has no valid support: {r}")
            selected = rng.choice(len(i), min(len(i), 256), replace=False)
            blocks.append((i[selected] + a, j[selected] + c, value))
            log.append({**r, "observed_pixels": len(selected), "photometric_versions": len(PHOTOMETRIC_GAINS)})
        for gain in PHOTOMETRIC_GAINS:
            features = dark_features(np.clip(rgb * gain, 0, 1), support)
            for i, j, value in blocks:
                samples.append(features[i, j])
                classes.extend([value] * len(i))
    return np.concatenate(samples), np.asarray(classes), log


def render(model, data):
    valid = data[7] == 1
    features = dark_features(data[:3], valid)
    score = np.zeros(valid.shape, dtype="float32")
    score[valid] = model.predict_proba(features[valid])[:, 1]
    floor = minimum_filter(np.where(valid, score, 1), size=3)
    smooth = uniform_filter(score, 3) / np.maximum(uniform_filter(valid.astype("float32"), 3), 1e-5)
    interior = .65 * floor + .35 * smooth
    edge = np.maximum(score - floor, 0)
    return np.where(valid, np.stack([score, interior, edge]), 0).clip(0, 1)


def prepare(source, split, manifest, archived, old_rois, new_rois, output):
    previous = json.loads(archived.read_bytes())
    if digest(split) != previous["split_sha256"] or digest(manifest) != previous["cache_manifest_sha256"]:
        raise ValueError("Archived tensor provenance does not match candidate A")
    selected = {r["sample_id"]: r["split"] for r in table(split)}
    ids = {part: sorted(r["sample_id"] for r in table(manifest)
                        if selected[r["sample_id"]] == r["split"] == part)
           for part in ("train", "val")}
    if len(ids["train"]) != previous["train_tiles"] or len(ids["val"]) != previous["validation_tiles"]:
        raise ValueError("Split sizes differ from archived tensor provenance")
    output.mkdir(parents=True, exist_ok=False)
    old = output / "old_tensors"
    new = output / "new_tensors"
    old.mkdir()
    new.mkdir()
    source_hashes = {}
    for name in ("train_x", "train_y", "train_valid", "train_area", "val_x"):
        live = (source / f"{name}.npy").resolve(strict=True)
        (old / live.name).symlink_to(live)
        source_hashes[name] = digest(live)
        if name not in ("train_x", "val_x"):
            (new / live.name).symlink_to(live)

    train_tensor = np.load(old / "train_x.npy", mmap_mode="r", allow_pickle=False)
    if train_tensor.shape != (len(ids["train"]), 8, 256, 256):
        raise ValueError("Unexpected training tensors")
    train = dict(zip(ids["train"], train_tensor, strict=True))
    features, classes, log = roi_samples(train, table(old_rois) + table(new_rois))
    model = HistGradientBoostingClassifier(max_iter=54, max_leaf_nodes=19, max_depth=6,
                                           learning_rate=.10, random_state=ROI_SEED, early_stopping=False)
    model.fit(features, classes, sample_weight=compute_sample_weight("balanced", classes))
    joblib.dump(model, output / "frozen_prior.joblib", compress=3)
    save(output / "training_rois.json", log)
    save(output / "frozen_prior.json", {
        "prior_sha256": digest(output / "frozen_prior.joblib"), "split_sha256": digest(split),
        "cache_manifest_sha256": digest(manifest), "code_sha256": digest(Path(__file__)), "target_split": "train",
        "roi_sha256": {str(path): digest(path) for path in (old_rois, new_rois)},
        "measured_roi_pixels": sum(r["observed_pixels"] for r in log), "training_feature_rows": len(classes),
        "positive_feature_rows": int(classes.sum()), "train_roi_count": len(log),
        "train_roi_ids": sorted({r["sample_id"] for r in log}), "photometric_gains": PHOTOMETRIC_GAINS,
        "reference_tensor_sha256": source_hashes, "validation_ids": ids["val"], "candidate_test_read": False,
    })
    print(f"Frozen on {len(log)} training ROIs / {len(classes)} feature rows", flush=True)
    for part, before in (("train", train_tensor),
                         ("val", np.load(old / "val_x.npy", mmap_mode="r", allow_pickle=False))):
        if before.shape != (len(ids[part]), 8, 256, 256):
            raise ValueError(f"Unexpected {part} tensors")
        after = np.lib.format.open_memmap(new / f"{part}_x.npy", mode="w+", dtype="float32", shape=before.shape)
        for ii, data in enumerate(before):
            after[ii] = data
            after[ii, 4:7] = render(model, data)
            if (ii + 1) % 100 == 0:
                print(f"{part} evidence: {ii+1}/{len(before)}", flush=True)
        after.flush()
    save(output / "prepare_complete.json", {
        "counts": {p: len(tiles) for p, tiles in ids.items()}, "candidate_test_read": False,
        "new_tensor_sha256": {part: digest(new / f"{part}_x.npy") for part in ids},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "split", "manifest", "archived", "old_rois", "new_rois", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    prepare(args.source, args.split, args.manifest, args.archived, args.old_rois, args.new_rois, args.output)
