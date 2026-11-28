"""Compare paired weight experiments at the same attainable validation missed area."""

import argparse
import json
from pathlib import Path

import numpy as np

from check_matched_missed_area import compare_at_target, evaluate_scores, load_units
from run_validation_ablation import digest, keyed_csv, read_csv, write_csv


PAIRED_GROUPS = ("all_val", "1438", "1074", "1577", "top10_fn_rf50", "top10_fp_rf50", "apparent_water_rois")
FIELDS = ("fp_m2", "fn_m2", "mean_absolute_area_error_m2", "iou")


def summarize(index, seeds, arm):
    result = {"arm": arm, "seeds": len(seeds)}
    for group in PAIRED_GROUPS:
        for field in FIELDS:
            values = [index[seed, arm, group][field] for seed in seeds]
            key = f"{group}_{field}"
            result[f"{key}_mean"] = float(np.mean(values))
            result[f"{key}_std"] = float(np.std(values, ddof=1))
    return result


def run(manifest_path, cases_path, reference, roi_path, design_path, scores, prior, output):
    design = json.loads(design_path.read_bytes())
    inputs = json.loads((scores / "inputs.json").read_bytes())
    fit = json.loads((scores / "fit_complete.json").read_bytes())
    if inputs["test_read"] or fit["test_read"] or inputs["study_design_sha256"] != digest(design_path):
        raise ValueError("Expected the frozen validation-only experiment")
    cases = {r["sample_id"]: r for r in read_csv(cases_path)}
    if any(r["split"] != "val" for r in cases.values()) or len(cases) != inputs["split_counts"]["val"]:
        raise ValueError("Invalid validation case set")
    if {p.stem for p in reference.glob("*.tif")} != set(cases):
        raise ValueError("Reference raster IDs differ from validation cases")
    rois = [r for r in read_csv(roi_path) if r["landcover_proxy"] == "apparent_open_water"]
    units, rf = load_units(keyed_csv(manifest_path), cases, reference)
    rf_metrics = evaluate_scores("rf65", rf, .65, units, cases, rois)
    target = rf_metrics[0]["fn_m2"]
    positive_weights = np.concatenate([area[y & valid] for y, valid, area in units.values()])
    result, zone_rows, fingerprints = [], [], {}
    zones = {}
    for sid in ("1438", "1074", "1577"):
        path = prior / f"{sid}.npy"
        _, inside, edge = np.load(path, allow_pickle=False)
        valid = units[sid][1]
        zones[sid] = {"interior": valid & (inside >= .7),
                      "shoreline": valid & (inside < .7) & (edge >= .35),
                      "other": valid & (inside < .7) & (edge < .35)}
    prior_hashes = {sid: digest(prior / f"{sid}.npy") for sid in zones}
    for seed in design["seeds"]:
        run_path = scores / f"seed_{seed}"
        for arm in design["arm_order"]:
            score_file = run_path / f"{arm}_val_scores.npy"
            fingerprints[str(score_file.relative_to(scores))] = digest(score_file)
            maps = np.load(score_file, allow_pickle=False, mmap_mode="r")
            shape = (len(units), *next(iter(units.values()))[0].shape)
            if maps.shape != shape:
                raise ValueError(f"Unexpected validation score shape: {score_file}")
            values = {sid: np.where(valid, scores, np.nan)
                      for (sid, (_, valid, _)), scores in zip(units.items(), maps, strict=True)}
            metrics = compare_at_target(arm, values, units, cases, rois, positive_weights, target)
            gap = (metrics[0]["fn_m2"] - target) / target
            if abs(gap) > design["global_fn_max_relative_gap"]:
                raise ValueError(f"Cannot attain fixed global FN tolerance: {seed}/{arm}/{gap:.3%}")
            result.extend({"seed": seed, **row, "global_fn_relative_gap": gap} for row in metrics)
            cutoff = metrics[0]["threshold"]
            for sid, regions in zones.items():
                truth, _, area = units[sid]
                predicted = values[sid] > cutoff
                for region, mask in regions.items():
                    zone_rows.append({"seed": seed, "arm": arm, "sample_id": sid, "zone": region,
                                      "fp_m2": float(area[mask & predicted & ~truth].sum()),
                                      "fn_m2": float(area[mask & ~predicted & truth].sum())})
    if len(fingerprints) != fit["runs"]:
        raise ValueError("Number of scored runs differs from the fitted set")

    index = {(r["seed"], r["arm"], r["group"]): r for r in result}
    paired = []
    for seed, arm, group in index:
        for baseline in ("p0", "w1"):
            if arm != baseline:
                row, control = index[seed, arm, group], index[seed, baseline, group]
                paired.append({"seed": seed, "arm": arm, "baseline": baseline, "group": group,
                               **{f"delta_{key}": row[key] - control[key] for key in FIELDS}})

    gates = []
    for arm in design["arm_order"]:
        if arm in ("p0", "w1"):
            continue
        for baseline in ("p0", "w1"):
            checks = {"1438_fp_better": ("1438", "fp_m2", 0), "1074_fp_better": ("1074", "fp_m2", 0),
                      "1577_fn_no_increase": ("1577", "fn_m2", 1),
                      "high_fn_no_increase": ("top10_fn_rf50", "fn_m2", 1)}
            passed = {check: sum(index[s, arm, g][k] - index[s, baseline, g][k] < tolerance
                                 for s in design["seeds"]) for check, (g, k, tolerance) in checks.items()}
            together = sum(all(index[s, arm, g][k] - index[s, baseline, g][k] < tolerance
                               for g, k, tolerance in checks.values()) for s in design["seeds"])
            gates.append({"arm": arm, "baseline": baseline, **passed, "all_checks_together": together})

    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "rf65_val.csv", rf_metrics)
    write_csv(output / "per_seed_metrics.csv", result)
    write_csv(output / "paired_deltas.csv", paired)
    write_csv(output / "gate_counts.csv", gates)
    write_csv(output / "case_zone_metrics.csv", zone_rows)
    write_csv(output / "seed_summary.csv", [summarize(index, design["seeds"], arm) for arm in design["arm_order"]])
    (output / "summary.json").write_text(json.dumps({
        "status": "COMPLETED", "fitted_runs": fit["runs"], "validation_tiles": len(units),
        "test_read": False, "target_fn_m2": target, "max_observed_global_fn_gap": max(abs(r["global_fn_relative_gap"]) for r in result),
        "validation_cases_sha256": digest(cases_path), "manifest_sha256": digest(manifest_path),
        "source_inputs_sha256": digest(scores / "inputs.json"), "roi_sha256": digest(roi_path),
        "scoring_code_sha256": digest(__file__), "scores_sha256": fingerprints, "case_prior_sha256": prior_hashes,
        "joint_pass_vs_w1_all_seeds": [r["arm"] for r in gates
                                      if r["baseline"] == "w1" and r["all_checks_together"] == len(design["seeds"])],
        "gate": "FP strictly lower on 1438 and 1074, FN no increase (1 m2 numerical tolerance) on 1577 and RF50 top-FN group",
        "threshold_selection": "Closest attainable validation FN area; tied scores kept together",
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("manifest", "cases", "reference", "rois", "design", "scores", "prior", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.manifest, args.cases, args.reference, args.rois, args.design, args.scores, args.prior, args.output)
