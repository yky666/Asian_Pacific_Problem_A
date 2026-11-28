"""Optical water evidence from documented, training-only visual sample regions."""

import csv

import numpy as np
from scipy.ndimage import minimum_filter, uniform_filter
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight


def predictors(rgb, valid):
    normalized = np.where(valid[None], rgb / 255.0, 0).astype("float32")
    intensity = normalized.mean(axis=0)
    support = uniform_filter(valid.astype("float32"), size=7)
    mean = uniform_filter(intensity, 7) / np.maximum(support, 1e-5)
    second = uniform_filter(intensity ** 2, 7) / np.maximum(support, 1e-5)
    chroma = normalized / np.maximum(normalized.sum(axis=0), 0.025)
    return np.stack([*normalized, *chroma, mean, np.maximum(second - mean ** 2, 0) ** 0.5,
                     intensity - mean], axis=-1)


def fit_water(data_by_id, roi_path, seed):
    with roi_path.open(encoding="utf-8-sig", newline="") as source:
        rois = list(csv.DictReader(source))
    rng = np.random.default_rng(seed)
    samples, classes, log = [], [], []
    for region in rois:
        sid = region["sample_id"]
        if sid not in data_by_id:
            raise ValueError(f"Water evidence ROI outside training: {sid}")
        rgb, support = data_by_id[sid]
        r0, r1, c0, c1 = (int(region[key]) for key in ("row_start", "row_end", "col_start", "col_end"))
        if not (0 <= r0 < r1 <= 256 and 0 <= c0 < c1 <= 256):
            raise ValueError(f"ROI beyond tile bounds: {sid}")
        sl = np.s_[r0:r1, c0:c1]
        x = predictors(rgb, support)[sl][support[sl]]
        if not len(x):
            raise ValueError(f"Water ROI has no valid pixels: {sid}")
        idx = rng.choice(len(x), min(256, len(x)), replace=False)
        value = int(region["water_visible"])
        samples.append(x[idx])
        classes.extend([value] * len(idx))
        log.append({**region, "sampled_pixels": len(idx)})
    model = HistGradientBoostingClassifier(max_iter=32, max_leaf_nodes=15, max_depth=5,
                                           learning_rate=0.12, random_state=seed, early_stopping=False)
    model.fit(np.concatenate(samples), classes, sample_weight=compute_sample_weight("balanced", classes))
    return model, log


def water_inputs(model, rgb, support):
    score = np.zeros(support.shape, dtype="float32")
    vec = predictors(rgb, support)
    score[support] = model.predict_proba(vec[support])[:, 1]
    interior = minimum_filter(score, size=5)
    edge = np.maximum(score - interior, 0)
    return np.stack((score, interior, edge))
