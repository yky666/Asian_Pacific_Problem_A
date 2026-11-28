"""Check the shared validation grid before comparing an A2 output to A1."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import rasterio


def files(root):
    return {p.stem: p for p in root.glob("*.tif")}


def read_prediction(path):
    with rasterio.open(path) as ds:
        geometry = (ds.shape, ds.crs, ds.transform)
        names = ds.descriptions
        score, binary, valid = (ds.read(names.index(n) + 1)
                                for n in ("rf_score", "rf_label1", "common_valid"))
    if not np.isin(valid, (0, 1)).all():
        raise ValueError(f"Invalid support values in {path}")
    support = valid == 1
    if not support.any() or not np.isfinite(score[support]).all() or (
        (score[support] < 0) | (score[support] > 1)
    ).any() or not np.isin(binary[support], (0, 1)).all():
        raise ValueError(f"Invalid valid-pixel scores or labels in {path}")
    if not np.isnan(score[~support]).all() or not np.isnan(binary[~support]).all():
        raise ValueError(f"Values outside valid support in {path}")
    return geometry, support


def verify(cases, baseline, candidate):
    with cases.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    expected = {row["sample_id"] for row in rows}
    originals, replacements = files(baseline), files(candidate)
    if len(rows) != len(expected) or any(row["split"] != "val" for row in rows):
        raise ValueError("Expected unique validation-only case IDs")
    if not (expected == originals.keys() == replacements.keys()):
        raise ValueError("Compared output IDs must match the same validation cases")
    pixels = 0
    for sid in sorted(expected):
        baseline_grid, baseline_support = read_prediction(originals[sid])
        if originals[sid].resolve() == replacements[sid].resolve():
            candidate_grid, candidate_support = baseline_grid, baseline_support
        else:
            candidate_grid, candidate_support = read_prediction(replacements[sid])
        if baseline_grid != candidate_grid or not np.array_equal(baseline_support, candidate_support):
            raise ValueError(f"Different CRS, affine, shape or valid support: {sid}")
        pixels += int(baseline_support.sum())
    return {"status": "PASS", "validation_pairs": len(expected), "common_valid_pixels": pixels,
            "mode": "A1 fixture self-check" if baseline.resolve() == candidate.resolve() else "A1 to candidate"}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cases", "baseline", "candidate"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    print(json.dumps(verify(a.cases, a.baseline, a.candidate), indent=2))
