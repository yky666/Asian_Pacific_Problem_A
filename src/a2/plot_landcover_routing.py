"""Plot the land-cover first stage and selected flood overlays for validation tiles."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import rasterio

from plot_weight_diagnostics import COLORS
from replay_team_rf import load
from run_landcover_routing import CLASSES, FOUR_GROUP_NAMES, LABELS, align_atlas, four_group_map
from run_validation_ablation import keyed_csv, read_csv
from water_evidence import predictors


IDS = ("1438", "1074", "1577")
PALETTE = ["#585858", "#006400", "#ffbb22", "#ffff4c", "#f096ff", "#fa0000",
           "#b4b4b4", "#f0f0f0", "#0064c8", "#0096a0", "#00cf75", "#fae6a0"]


def main(audit, run, output):
    recorded = json.loads((run / "run.json").read_bytes())
    grouped = bool(recorded.get("worldcover_grouping"))
    split_wetlands = grouped and recorded["worldcover_grouping"].get("90") == 90
    model = joblib.load(run / "seed_42.joblib")
    cutoffs = {r["arm"]: float(r["threshold"]) for r in read_csv(run / "matched_metrics.csv")
               if r["seed"] == "42" and r["group"] == "all_val"}
    manifest = keyed_csv(audit / "manifest.csv")
    metadata = {str(r["sample_id"]): r for r in map(json.loads, (audit / "raster_metadata.jsonl").read_text().splitlines())}
    fig, axes = plt.subplots(3, 6, figsize=(15.6, 8.4), layout="constrained")
    fig.get_layout_engine().set(rect=(0, .085, 1, .915))
    fig.suptitle("A2 validation · Historical land-cover routing and learned RGB routing · Seed 42")
    visible = set()
    with ExitStack() as stack:
        sources = [stack.enter_context(rasterio.open(p)) for p in recorded["atlas"]]
        for row, sid in enumerate(IDS):
            x, y, valid, area, profile = load(manifest[sid], metadata[sid])
            atlas = align_atlas(profile, sources)
            if grouped:
                atlas = four_group_map(atlas, split_wetlands)
            rgb = np.where(valid, x[3:6], 0).transpose(1, 2, 0) / 255
            spectrum = predictors(x[3:6], valid)
            probs = model["stage1"].predict_proba(spectrum[valid])
            classes = model["stage1"].classes_
            predicted = np.zeros(valid.shape, dtype="uint8")
            predicted[valid] = classes[probs.argmax(axis=1)]
            feat = x[:, valid].T
            pooled = model["pooled"].predict_proba(feat)[:, 1].astype("float32")
            hard = pooled.copy()
            soft = pooled.astype("float64")
            for k, code in enumerate(classes):
                if code not in model["experts"]:
                    continue
                active = (atlas[valid] == code) | (probs[:, k] > 0)
                value = pooled.copy()
                value[active] = model["experts"][code].predict_proba(feat[active])[:, 1]
                hard[atlas[valid] == code] = value[atlas[valid] == code]
                soft += probs[:, k] * (value - pooled)
            axes[row, 0].imshow(rgb)
            axes[row, 0].set_title(f"{sid} pre-event RGB")
            for ax, raster, name in ((axes[row, 1], atlas, "WorldCover 2021"),
                                     (axes[row, 2], predicted, "Stage 1: RGB land cover")):
                v = np.searchsorted(LABELS, raster)
                visible.update(np.unique(v[valid]))
                ax.imshow(np.ma.masked_where(~valid, v), cmap=ListedColormap(PALETTE), vmin=0, vmax=len(LABELS)-1)
                ax.set_title(name)
            for col, name, scores, title in ((3, "pooled", pooled, "Shared flood model"),
                    (4, "atlas_experts", hard, "Atlas experts"),
                    (5, "rgb_stage1_soft", soft.clip(0, 1), "Stage 1 + weighted experts")):
                val = np.zeros(valid.shape, dtype=bool)
                val[valid] = scores.astype("float32") > cutoffs[name]
                state = np.where(valid, np.where(y, np.where(val, 1, 3), np.where(val, 2, 0)), 0)
                ax = axes[row, col]
                ax.imshow(rgb)
                ax.imshow(state, cmap=ListedColormap(COLORS), vmin=0, vmax=3, alpha=.88)
                ax.set_title(f"{title}\nFP {area[state==2].sum()/1e6:.3f}, FN {area[state==3].sum()/1e6:.3f} km²",
                             fontsize=9)
    for ax in axes.flat:
        ax.set_axis_off()
    display = FOUR_GROUP_NAMES if grouped else CLASSES
    if split_wetlands:
        display = {**display, 80: CLASSES[80], 90: CLASSES[90]}
    handles = [Patch(color=PALETTE[k], label=display[LABELS[k]]) for k in sorted(visible)]
    handles += [Patch(color=c, label=s) for c, s in zip(COLORS[1:], ("True positive", "False positive", "False negative"))]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(.5, .012), fontsize=9)
    fig.savefig(output, dpi=145, bbox_inches="tight", pad_inches=.18)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("audit", "run", "output"):
        parser.add_argument(arg, type=Path)
    a = parser.parse_args()
    main(a.audit, a.run, a.output)
