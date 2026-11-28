"""Evaluate frozen optical evidence and same-architecture runs on validation only."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle
import numpy as np
import rasterio

from check_matched_missed_area import compare_at_target, evaluate_scores, load_units
from plot_weight_diagnostics import COLORS
from run_validation_ablation import digest, keyed_csv, read_csv, write_csv


REGIONS = {"1438": {"upper_right": (0, 82, 178, 256)},
           "1074": {"central_channel": (84, 150, 86, 242), "lower_channel": (174, 256, 20, 244)},
           "1577": {"whole_tile": (0, 256, 0, 256)}}
FIELDS = ("fp_m2", "fn_m2", "mean_absolute_area_error_m2", "iou")


def focus_summary(units, stacks, ids, archived_w1):
    rows = []
    for sid, regions in REGIONS.items():
        i = ids.index(sid)
        truth, valid, area = units[sid]
        rgb = stacks["old"][i, :3]
        with rasterio.open(archived_w1 / f"{sid}.tif") as source:
            if not np.array_equal(source.read(3) == 1, valid):
                raise ValueError(f"Different archived W1 coverage for {sid}")
            archive_fp = (source.read(2) == 1) & ~truth
        for region, (r0, r1, c0, c1) in regions.items():
            focus = np.zeros_like(valid)
            focus[r0:r1, c0:c1] = True
            for subset, mask in (("all_valid", focus & valid), ("archived_w1_fp", focus & valid & archive_fp)):
                if not mask.any():
                    continue
                weight = area[mask]
                total = weight.sum()
                for version, tensor in stacks.items():
                    water, interior, edge = tensor[i, 4:7][:, mask]
                    rows.append({"sample_id": sid, "region": region, "subset": subset, "evidence": version,
                                 "area_m2": float(total), "median_rgb_dn": float(np.median(rgb[:, mask].mean(0)) * 255),
                                 "median_water": float(np.median(water)),
                                 "median_interior": float(np.median(interior)),
                                 "median_shoreline": float(np.median(edge)),
                                 "area_fraction_score_ge_0p5": float(weight[water >= .5].sum() / total),
                                 "area_fraction_interior_ge_0p7": float(weight[interior >= .7].sum() / total)})
    return rows


def draw(sid, unit, stacks, idx, masks, seed, output):
    truth, valid, area = unit
    rgb = stacks["old"][idx, :3].transpose(1, 2, 0)
    before, after = (stacks[key][idx, 4] for key in ("old", "new"))
    fig, axes = plt.subplots(2, 4, figsize=(12, 7), layout="constrained")
    fig.suptitle(f"A2 validation {sid}  |  Optical evidence and matched-FN W1, seed {seed}", fontsize=15)
    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title("Pre-event RGB")
    for axis, score, title in zip(axes[0, 1:3], (before, after), ("Old water evidence", "New water evidence")):
        layer = axis.imshow(np.ma.masked_where(~valid, score), vmin=0, vmax=1, cmap="viridis")
        axis.set_title(title)
    fig.colorbar(layer, ax=axes[0, 1:3], shrink=.6, pad=.02)
    delta = axes[0, 3].imshow(np.ma.masked_where(~valid, after - before), vmin=-1, vmax=1, cmap="coolwarm")
    axes[0, 3].set_title("New minus old evidence")
    fig.colorbar(delta, ax=axes[0, 3], shrink=.6, pad=.02)
    axes[1, 0].imshow(rgb)
    axes[1, 0].imshow(np.ma.masked_where(~(truth & valid), truth), vmin=0, vmax=1,
                      cmap=ListedColormap(["none", COLORS[1]]), alpha=.85)
    axes[1, 0].set_title("Official label 1")
    for axis, (key, p) in zip(axes[1, 1:3], masks.items()):
        error = np.where(valid, np.where(truth, np.where(p, 1, 3), np.where(p, 2, 0)), 0)
        axis.imshow(rgb)
        axis.imshow(error, vmin=0, vmax=3, cmap=ListedColormap(COLORS), alpha=.88)
        axis.set_title(f"{key.title()} FP {area[error==2].sum()/1e6:.3f} / FN {area[error==3].sum()/1e6:.3f} km²",
                       fontsize=10)
    old_fp, new_fp = (p & valid & ~truth for p in masks.values())
    colors = ["none", "#00bfd2", COLORS[2], "#e2e2e2"]
    axes[1, 3].imshow(rgb)
    axes[1, 3].imshow(np.where(old_fp, np.where(new_fp, 3, 1), np.where(new_fp, 2, 0)),
                      vmin=0, vmax=3, cmap=ListedColormap(colors), alpha=.91)
    axes[1, 3].set_title("False-positive change")
    for axis in axes.flat:
        axis.set_axis_off()
        if sid != "1577":
            for r0, r1, c0, c1 in REGIONS[sid].values():
                axis.add_patch(Rectangle((c0-.5, r0-.5), c1-c0, r1-r0, fill=False, ec="white", lw=.9, ls="--"))
    fig.legend([Patch(color=c) for c in [COLORS[1], COLORS[3], *colors[1:]]],
               ["True positive", "False negative", "Removed FP (change panel)", "False positive / added FP",
                "Retained FP (change panel)"], loc="lower center", ncol=5, bbox_to_anchor=(.5, -.025),
               frameon=False, fontsize=9)
    fig.savefig(output / f"{sid}_old_new.png", dpi=160, bbox_inches="tight", pad_inches=.18)
    plt.close(fig)


def run(manifest, cases_path, reference, rois_path, design_path, data, fit, archive, output):
    design = json.loads(design_path.read_bytes())
    done = json.loads((fit / "fit_complete.json").read_bytes())
    frozen = json.loads((data / "frozen_prior.json").read_bytes())
    if done["candidate_test_read"] or frozen["candidate_test_read"] or done["sha256"]["design"] != digest(design_path):
        raise ValueError("Expected matching validation-only run")
    cases = {r["sample_id"]: r for r in read_csv(cases_path)}
    ids = sorted(cases)
    if ids != frozen["validation_ids"] or any(r["split"] != "val" for r in cases.values()):
        raise ValueError("Validation case IDs differ from frozen tensor order")
    rois = [r for r in read_csv(rois_path) if r["landcover_proxy"] == "apparent_open_water"]
    units, rf = load_units(keyed_csv(manifest), cases, reference)
    target = evaluate_scores("rf65", rf, .65, units, cases, rois)[0]["fn_m2"]
    positives = np.concatenate([a[y & v] for y, v, a in units.values()])
    stacks = {label: np.load(data / f"{label}_tensors" / "val_x.npy", mmap_mode="r", allow_pickle=False)
              for label in ("old", "new")}
    focus = focus_summary(units, stacks, ids, archive)
    records, hashes, display_masks = [], {}, {}
    first_seed = design["seeds"][0]
    for seed in design["seeds"]:
        for arm in design["arm_order"]:
            for prior in ("old", "new"):
                path = fit / f"seed_{seed}" / prior / f"{arm}_val_scores.npy"
                arr = np.load(path, mmap_mode="r", allow_pickle=False)
                if arr.shape != (len(units), 256, 256):
                    raise ValueError(f"Validation score shape mismatch: {path}")
                hashes[str(path.relative_to(fit))] = digest(path)
                values = {sid: np.where(v, layer, np.nan)
                          for (sid, (_, v, _)), layer in zip(units.items(), arr, strict=True)}
                metrics = compare_at_target(arm, values, units, cases, rois, positives, target)
                gap = (metrics[0]["fn_m2"] - target) / target
                if abs(gap) > design["global_fn_max_relative_gap"]:
                    raise ValueError(f"Could not match total validation FN for {seed}/{arm}/{prior}: {gap:.3%}")
                records.extend({"seed": seed, "evidence": prior, **r, "global_fn_relative_gap": gap} for r in metrics)
                if seed == first_seed and arm == design["primary_arm"]:
                    for sid in REGIONS:
                        display_masks.setdefault(sid, {})[prior] = values[sid] > metrics[0]["threshold"]
    if len(hashes) != done["seed_arm_evidence_combinations"]:
        raise ValueError("Fit and score combination counts differ")
    index = {(r["seed"], r["arm"], r["group"], r["evidence"]): r for r in records}
    pairs = []
    for (seed, arm, group, evidence), old in index.items():
        if evidence == "old":
            new = index[seed, arm, group, "new"]
            pairs.append({"seed": seed, "arm": arm, "group": group,
                          **{f"delta_{key}": new[key] - old[key] for key in FIELDS}})
    means = []
    for arm in design["arm_order"]:
        for group in dict.fromkeys(r["group"] for r in records):
            row = {"arm": arm, "group": group}
            for key in FIELDS:
                for prior in ("old", "new"):
                    row[f"{prior}_{key}"] = float(np.mean([index[s, arm, group, prior][key] for s in design["seeds"]]))
                row[f"delta_{key}"] = row[f"new_{key}"] - row[f"old_{key}"]
            means.append(row)
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "coverage_focus.csv", focus)
    write_csv(output / "per_seed_metrics.csv", records)
    write_csv(output / "paired_deltas.csv", pairs)
    write_csv(output / "mean_metrics.csv", means)
    for sid, masks in display_masks.items():
        draw(sid, units[sid], stacks, ids.index(sid), masks, first_seed, output)
    (output / "summary.json").write_text(json.dumps({
        "status": "COMPLETED", "validation_tiles": len(units), "matched_fn_target_m2": target,
        "no_candidate_test_reads": True, "scored_run_count": len(hashes),
        "max_relative_fn_gap": max(abs(r["global_fn_relative_gap"]) for r in records),
        "primary_arm": design["primary_arm"], "cases_sha256": digest(cases_path),
        "manifest_sha256": digest(manifest), "source_fit_sha256": digest(fit / "fit_complete.json"),
        "scoring_code_sha256": digest(Path(__file__)), "validation_scores_sha256": hashes,
        "focus_pixel_windows": REGIONS,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("manifest", "cases", "reference", "rois", "design", "data", "fit", "archive", "output"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    run(a.manifest, a.cases, a.reference, a.rois, a.design, a.data, a.fit, a.archive, a.output)
