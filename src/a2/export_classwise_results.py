"""Report land-cover subgroups and physical terrain-band errors on the frozen A2 validation set."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, stdev

import joblib
import numpy as np

from audit_complete_validation import cached_inputs, guarded_divide
from check_matched_missed_area import load_units
from run_environment_ablation import ALL
from run_validation_ablation import keyed_csv, read_csv, write_csv
from summarize_landcover_counts import SETTINGS


def landcover_tables(runs):
    semantic, flood = [], []
    for variant, count, folder, label in SETTINGS:
        if count == 1 or variant == "fine_reference":
            continue
        run = runs / folder
        settings = json.loads((run / "run.json").read_bytes())
        names = {int(code): name for code, name in settings["class_codes"].items()}
        mapping = {int(code): int(group) for code, group in settings["worldcover_grouping"].items()}
        info = {(r["split"], int(r["code"])): r for r in read_csv(run / "class_support.csv")}
        semantic_file = run.parent / (run.name + "_audit")
        confusion = read_csv(run / "stage1_validation_confusion.csv")
        base_counts = defaultdict(int)
        stage1_seeds = sorted({r["seed"] for r in confusion})
        for row in confusion:
            base_counts[row["seed"], int(row["reference_wc_code"]), int(row["predicted_code"])] = int(row["pixels"])
        for c in names:
            if c == 0:
                continue
            rows = []
            for seed in stage1_seeds:
                tp = base_counts[seed, c, c]
                actual = sum(base_counts[seed, c, p] for p in names)
                predicted = sum(base_counts[seed, n, c] for n in names)
                rows.append((guarded_divide(tp, predicted), guarded_divide(tp, actual),
                             guarded_divide(tp, actual + predicted - tp)))
                if actual != int(info["val", c]["pixels"]):
                    raise ValueError(f"Reference support mismatch: {folder}/{seed}/{c}")
            semantic.append({"taxonomy": variant, "taxonomy_label": label, "code": c, "class": names[c],
                             "train_pixels": int(info["train", c]["pixels"]), "val_tiles": int(info["val", c]["tiles"]),
                             "val_pixels": int(info["val", c]["pixels"]),
                             **{f"{metric}_{stat}": (fn([x[j] for x in rows if x[j] is not None])
                                                     if sum(x[j] is not None for x in rows) >= minimum else None)
                                for j, metric in enumerate(("precision", "recall", "iou"))
                                for stat, fn, minimum in (("mean", mean, 1), ("sd", stdev, 2))}})
        raw_errors = read_csv(semantic_file / "by_original_landcover.csv")
        values = defaultdict(lambda: np.zeros(6, dtype="float64"))
        for row in raw_errors:
            c = mapping.get(int(row["code"]), 0)
            key = row["seed"], row["arm"], c
            values[key] += [float(row[k]) for k in ("fp", "fn", "tp", "tn", "fp_m2", "fn_m2")]
        for arm in sorted({r["arm"] for r in raw_errors}):
            for c in names:
                if int(info["val", c]["pixels"]) == 0:
                    continue
                by_seed = [values[s, arm, c] for s in stage1_seeds]
                count_matrix = np.stack(by_seed)
                if not np.all(count_matrix[:, :4].sum(axis=1) == int(info["val", c]["pixels"])):
                    raise ValueError(f"Flood class mask does not conserve validation pixels: {variant}/{arm}/{c}")
                metrics = []
                for fp, fn, tp, tn, fp_m2, fn_m2 in by_seed:
                    metrics.append((fp_m2, fn_m2, guarded_divide(fp, fp + tn), guarded_divide(fn, fn + tp),
                                    guarded_divide(tp, tp + fp + fn)))
                flood.append({"taxonomy": variant, "arm": arm, "code": c, "class": names[c],
                              "val_pixels": int(info["val", c]["pixels"]),
                              "val_label1_pixels": int(info["val", c]["label1_pixels"]),
                              **{k: mean(z) if (z := [r[j] for r in metrics if r[j] is not None]) else None
                                 for j, k in enumerate(("fp_m2", "fn_m2", "pixel_fpr", "pixel_fnr", "flood_iou"))}})
    return semantic, flood


def terrain_bands(runs, audit, raw, prepared, atlas, cases, reference):
    manifest = keyed_csv(audit / "manifest.csv")
    units, baseline = load_units(manifest, cases, reference)
    inputs = cached_inputs(runs, audit, prepared, raw, atlas, units, manifest)
    cuts = {r["seed"]: float(r["threshold"]) for r in read_csv(
        runs / "a2_environment_followup_v1" / "validation_metrics.csv")
        if r["group"] == "all_val" and r["arm"] == "terrain_history"}
    models = [("rf65", 42, {sid: baseline[sid][v] > .65 for sid, (_, v, _) in units.items()})]
    for seed, cutoff in cuts.items():
        bundle = joblib.load(runs / "a2_environment_followup_v1" / f"{seed}_terrain_history.joblib")
        cols = [ALL.index(x) for x in bundle["features"]]
        pred = {sid: bundle["model"].predict_proba(m[:, cols])[:, 1].astype("float32") > cutoff
                for sid, (m, _, _, _) in inputs.items()}
        models.append(("terrain_history", int(seed), pred))
    ranges = {"slope_deg": [0, 2, 5, 15, float("inf")],
              "hand_m": [-float("inf"), 2, 5, 15, float("inf")],
              "surface_elevation_m": [-float("inf"), 50, 100, 200, float("inf")]}
    output = []
    for model, seed, guesses in models:
        for feature, edges in ranges.items():
            terms = np.zeros((len(edges)-1, 6), dtype="float64")
            for sid, (y, m, area) in units.items():
                y, a, p = y[m], area[m], guesses[sid]
                values = inputs[sid][0][:, ALL.index(feature)]
                if not np.isfinite(values).all():
                    raise ValueError(f"Missing physical terrain data in validation: {sid}")
                for j, (lo, hi) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
                    g = (values >= lo) & (values < hi)
                    terms[j] += [int(g.sum()), int((g & y).sum()), a[g].sum(), a[g & y].sum(),
                                 a[g & p & ~y].sum(), a[g & ~p & y].sum()]
            if terms[:, 0].sum() != sum(v.sum() for _, v, _ in units.values()):
                raise ValueError(f"Terrain bins do not account for all valid pixels: {feature}")
            for lo, hi, (n, positives, total, truth, fp, fn) in zip(edges[:-1], edges[1:], terms, strict=True):
                output.append({"model": model, "seed": seed, "terrain_variable": feature, "band_min_inclusive": lo,
                               "band_max_exclusive": hi, "valid_pixels": int(n), "label1_pixels": int(positives),
                               "valid_area_m2": total, "label1_area_m2": truth, "fp_m2": fp, "fn_m2": fn,
                               "area_fpr": guarded_divide(fp, total - truth), "area_fnr": guarded_divide(fn, truth)})
    return output


def main(runs, audit, raw, prepared, atlas, cases, reference, output):
    output.mkdir(parents=True, exist_ok=False)
    semantic, flood = landcover_tables(runs)
    write_csv(output / "stage1_landcover_by_class.csv", semantic)
    write_csv(output / "stage2_flood_by_class.csv", flood)
    terrain = terrain_bands(runs, audit, raw, prepared, atlas, {r["sample_id"]: r for r in read_csv(cases)}, reference)
    write_csv(output / "flood_by_physical_terrain_bands.csv", terrain)
    print(f"Exported {len(semantic)} land-cover groups, {len(flood)} flood-by-class rows and {len(terrain)} terrain-band rows")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("runs", "audit", "raw", "prepared", "atlas", "cases", "reference", "output"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    main(a.runs, a.audit, a.raw, a.prepared, a.atlas, a.cases, a.reference, a.output)
