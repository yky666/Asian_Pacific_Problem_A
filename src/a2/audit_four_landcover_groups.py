"""Compare the four-class land-cover recipe to paired fine-class A2 runs."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
import rasterio

from audit_complete_validation import array_scores, evaluate, matched
from check_matched_missed_area import load_units
from run_landcover_routing import FOUR_GROUP_CODES, FOUR_GROUP_NAMES, align_atlas
from run_validation_ablation import digest, keyed_csv, read_csv, write_csv


def semantic_metrics(path, names, mapping, label_scale):
    keys = list(names)
    maps = defaultdict(lambda: np.zeros((len(keys), len(keys)), dtype="int64"))
    for row in read_csv(path):
        actual, pred = (int(row[k]) for k in ("reference_wc_code", "predicted_code"))
        if mapping is not None:
            actual, pred = mapping.get(actual, 0), mapping.get(pred, 0)
        if actual:
            maps[row["seed"]][keys.index(actual), keys.index(pred)] += int(row["pixels"])
    result = []
    for seed, matrix in maps.items():
        support = matrix.sum(axis=1)
        predicted = matrix.sum(axis=0)
        diagonal = matrix.diagonal()
        for i, name in enumerate(names.values()):
            if i:
                union = int(support[i] + predicted[i] - diagonal[i])
                result.append({"seed": seed, "label_scale": label_scale, "class": name, "support": int(support[i]),
                               "precision": float(diagonal[i]/predicted[i]) if predicted[i] else None,
                               "recall": float(diagonal[i]/support[i]) if support[i] else None,
                               "iou": float(diagonal[i]/union) if union else None,
                               "overall_agreement": float(diagonal.sum()/matrix.sum())})
    return result


def collapsed_semantics(path, combine_labels, label_scale):
    return semantic_metrics(path, FOUR_GROUP_NAMES, FOUR_GROUP_CODES if combine_labels else None, label_scale)


def run(audit, cases_path, reference, full, detailed, grouped, atlas, output, detail_audit=None):
    record = json.loads((grouped / "run.json").read_bytes())
    scope = json.loads((full / "scope.json").read_bytes())
    valid_groups = {k: set(v) for k, v in scope["groups"].items()}
    grouping = record["worldcover_grouping"]
    if scope["split_sha256"] != record["split_sha256"] or record["candidate_test_read"]:
        raise ValueError("Expected the same validation-only split")
    cases = {row["sample_id"]: row for row in read_csv(cases_path)}
    units, _ = load_units(keyed_csv(audit / "manifest.csv"), cases, reference)
    if set(units) != valid_groups["all_val"]:
        raise ValueError("Expected all validation tiles")
    positives = np.concatenate([a[y & v] for y, v, a in units.values()])
    original = {}
    with ExitStack() as stack:
        sources = [stack.enter_context(rasterio.open(p)) for p in sorted(atlas.glob("*N27*_Map.tif"))]
        for sid, (_, support, _) in units.items():
            with rasterio.open(reference / f"{sid}.tif") as grid:
                original[sid] = align_atlas(grid.profile, sources)[support]
    output.mkdir(parents=True, exist_ok=False)
    accum = [[], [], [], [], []]
    source_digests = {}
    mapped_codes = [int(code) for code in grouping] if grouping else []
    excluded = {sid: ~np.isin(classes, mapped_codes) for sid, classes in original.items()}
    use_fallback = bool(grouping and any(mask.any() for mask in excluded.values()))

    def add(arm, seed, data, source):
        measures = evaluate(grouped.name, arm, int(seed), data, source,
                            matched(data, units, positives, scope["target_fn_m2"]), units, valid_groups, original,
                            scope["grade_bounds_training_only"], scope["target_fn_m2"])
        for destination, rows in zip(accum, measures, strict=True):
            destination.extend(rows if isinstance(rows, list) else [rows])

    for scores_path in sorted(grouped.glob("*_val_scores.npy")):
        _, seed, arm = scores_path.stem.removesuffix("_val_scores").split("_", 2)
        data = array_scores(scores_path, units)
        add(arm, seed, data, str(scores_path))
        source_digests[scores_path.name] = digest(scores_path)
        if use_fallback and arm.startswith("rgb_stage1"):
            pooled_path = grouped / f"seed_{seed}_pooled_val_scores.npy"
            pooled = array_scores(pooled_path, units)
            fallback = {}
            for sid, (_, support, _) in units.items():
                mask = np.zeros_like(support)
                mask[support] = excluded[sid]
                fallback[sid] = np.where(mask, pooled[sid], data[sid])
            add(arm + "_fallback", seed, fallback, f"{scores_path} | out-of-scope atlas: {pooled_path}")
    expected = 21 if use_fallback else 15
    if len(accum[2]) != expected:
        raise ValueError(f"Expected {expected} seed/arm runs")

    detail_path = detail_audit or full
    detail_file = "by_original_landcover.csv" if detail_audit else "by_landcover.csv"
    detail = {(r["seed"], r["arm"], r["group"]): r for r in read_csv(detail_path / "by_group.csv")
              if r["study"] == detailed.name}
    detail_lc = {(r["seed"], r["arm"], r["code"]): r for r in read_csv(detail_path / detail_file)
                 if r["study"] == detailed.name}
    pairs = []
    columns = ("fp_m2", "fn_m2", "mean_absolute_area_error_m2", "iou", "precision", "recall", "dice",
               "weighted_relative_absolute_error", "signed_relative_area_bias", "grade_exact", "grade_sensitivity_cross")
    for r in accum[1]:
        keys = (str(r["seed"]), r["arm"], r["group"])
        previous = detail[keys[0], keys[1].removesuffix("_fallback"), keys[2]]
        pairs.append({"seed": keys[0], "arm": keys[1], "group": keys[2],
                      **{f"delta_{key}": float(r[key]) - float(previous[key]) for key in columns}})
    lc_pairs = []
    for r in accum[4]:
        if not r["class_valid_px"]:
            continue
        keys = (str(r["seed"]), r["arm"], str(r["code"]))
        previous = detail_lc[keys[0], keys[1].removesuffix("_fallback"), keys[2]]
        lc_pairs.append({"seed": keys[0], "arm": keys[1], "original_wc_code": keys[2], "landcover": r["landcover"],
                         **{f"fine_{k}": float(previous[k]) for k in ("fp_m2", "fn_m2", "fpr_area", "fnr_area")},
                         **{f"four_{k}": float(r[k]) for k in ("fp_m2", "fn_m2", "fpr_area", "fnr_area")}})
    if record.get("taxonomy_id"):
        names = {int(code): label for code, label in record["class_codes"].items()}
        code_map = {int(code): int(group) for code, group in grouping.items()}
        semantics = [*semantic_metrics(detailed / "stage1_validation_confusion.csv", names, code_map, "fine_merged_at_scoring"),
                     *semantic_metrics(grouped / "stage1_validation_confusion.csv", names, None, "trained_at_requested_resolution")]
        semantic_filename = "stage1_same_category_metrics.csv"
    else:
        split_wetlands = grouping and grouping.get("90") == 90
        label = "five_merged_at_scoring" if split_wetlands else "four_trained_directly" if grouping else "fine_trained"
        semantics = [*collapsed_semantics(detailed / "stage1_validation_confusion.csv", True, "fine_merged_at_scoring"),
                     *collapsed_semantics(grouped / "stage1_validation_confusion.csv", split_wetlands or not grouping, label)]
        semantic_filename = "stage1_common_four_category_metrics.csv"
    for file, rows in zip(("per_tile.csv", "by_group.csv", "run_thresholds.csv", "grade_confusion.csv",
                           "by_original_landcover.csv"), accum, strict=True):
        write_csv(output / file, rows)
    write_csv(output / "paired_deltas.csv", pairs)
    write_csv(output / "paired_deltas_by_original_landcover.csv", lc_pairs)
    write_csv(output / semantic_filename, semantics)
    (output / "scope.json").write_text(json.dumps({
        "status": "COMPLETE", "validation_tiles": len(units), "runs": len(accum[2]),
        "test_read": False, "target_fn_m2": scope["target_fn_m2"], "source_hashes": source_digests,
        "grade_bounds_training_only": scope["grade_bounds_training_only"], "split_sha256": record["split_sha256"],
        "stage1_precision_scope": "Atlas pixels in the selected groups only; agreement with historical WorldCover",
        "fallback": "Two additional score evaluations, routing atlas classes outside the four groups to the pooled model",
    }, indent=2))
    print(f"Verified and compared {len(accum[2])} runs × {len(units)} validation tiles", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("audit", "cases", "reference", "full", "detailed", "grouped", "atlas", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--detail-audit", type=Path)
    a = p.parse_args()
    run(a.audit, a.cases, a.reference, a.full, a.detailed, a.grouped, a.atlas, a.output, a.detail_audit)
