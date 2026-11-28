"""A2 spatial validation with terrain, historic water and river topology."""

import argparse
from contextlib import ExitStack
import json
from math import ceil, floor
from pathlib import Path

import joblib
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import Window, from_bounds

from check_matched_missed_area import compare_at_target, evaluate_scores, load_units
from prepare_environment_layers import NETWORK_NAMES, write_tif
from replay_team_rf import FEATURES, load
from run_landcover_routing import LABELS, SEEDS, align_atlas, augment, flood_model
from run_validation_ablation import digest, keyed_csv, read_csv, write_csv


TERRAIN = ("surface_elevation_m", "slope_deg", "hand_m")
WATER = ("jrc_occurrence_pct",)
EXTRA = (*TERRAIN, *WATER, *NETWORK_NAMES)
LAND = tuple(f"wc_{code}" for code in LABELS)
ALL = (*FEATURES, *LAND, *EXTRA)
DESIGN = {
    "imagery": FEATURES, "imagery_landcover": (*FEATURES, *LAND),
    "terrain": (*FEATURES, *LAND, *TERRAIN),
    "history": (*FEATURES, *LAND, *WATER),
    "network": (*FEATURES, *LAND, *NETWORK_NAMES),
    "all_factors": ALL,
    "static_only": (*LAND, *EXTRA),
}
PRIMARY_ARMS = tuple(DESIGN)
DESIGN.update({
    "terrain_history": (*FEATURES, *LAND, *TERRAIN, *WATER),
    "terrain_without_hand": (*FEATURES, *LAND, *TERRAIN[:2]),
})


def resample_assets(profile, sources, resampling):
    crs, transform = profile["crs"], profile["transform"]
    size = profile["height"], profile["width"]
    bounds = rasterio.transform.array_bounds(*size, transform)
    result = np.full((sources[0].count, *size), np.nan, dtype="float32")
    for source in sources:
        left, bottom, right, top = transform_bounds(crs, source.crs, *bounds)
        b = source.bounds
        left, bottom, right, top = max(left, b.left), max(bottom, b.bottom), min(right, b.right), min(top, b.top)
        if left >= right or bottom >= top:
            continue
        w = from_bounds(left, bottom, right, top, source.transform)
        x, y = max(0, floor(w.col_off) - 2), max(0, floor(w.row_off) - 2)
        endx = min(source.width, ceil(w.col_off + w.width) + 2)
        endy = min(source.height, ceil(w.row_off + w.height) + 2)
        window = Window(x, y, endx - x, endy - y)
        cube = source.read(window=window, masked=True).astype("float32").filled(np.nan)
        mapped = np.full_like(result, np.nan)
        reproject(cube, mapped, src_transform=source.window_transform(window), src_crs=source.crs, src_nodata=np.nan,
                  dst_transform=transform, dst_crs=crs, dst_nodata=np.nan, resampling=resampling)
        missing = np.isfinite(mapped) & ~np.isfinite(result)
        result[missing] = mapped[missing]
    return result


def environment(profile, groups):
    parts = [resample_assets(profile, group, method) for group, method in groups]
    if np.any((parts[3] < 0) | (parts[3] > 100)):
        raise ValueError("JRC water occurrence outside 0..100")
    return np.concatenate(parts)


def open_environment(stack, raw, prepared, area):
    paths = [sorted(raw.glob("*_DEM.tif")), sorted(prepared.glob("*_SLOPE.tif")),
             sorted(raw.glob("*_HAND.tif")), sorted(raw.glob("occurrence_*.tif")),
             [prepared / f"{area}_network.tif"]]
    methods = (Resampling.bilinear, Resampling.bilinear, Resampling.bilinear, Resampling.nearest, Resampling.nearest)
    if not all(paths):
        raise ValueError("Missing one or more environmental sources")
    return [([stack.enter_context(rasterio.open(p)) for p in bundle], method)
            for bundle, method in zip(paths, methods, strict=True)]


def feature_matrix(x, cover, env, valid):
    return np.column_stack((augment(x[:, valid].T, cover[valid]), env[:, valid].T))


def run(audit, split_path, cases_path, reference, roi_path, archive, atlas, raw, prepared, output, selected):
    if digest(split_path) != json.loads(archive.read_bytes())["split_sha256"]:
        raise ValueError("Candidate A hash mismatch")
    prepared_record = json.loads((prepared / "complete.json").read_bytes())
    if digest(raw / "validated_inventory.json") != prepared_record["raw_inventory_sha256"]:
        raise ValueError("Environmental inventory differs from audited preparation")
    manifest = keyed_csv(audit / "manifest.csv")
    split = keyed_csv(split_path)
    metadata = {str(r["sample_id"]): r for r in map(json.loads, (audit / "raster_metadata.jsonl").read_text().splitlines())}
    train = sorted(sid for sid, row in split.items() if row["split"] == "train")
    cases = {r["sample_id"]: r for r in read_csv(cases_path)}
    if set(cases) != {sid for sid, row in split.items() if row["split"] == "val"}:
        raise ValueError("Expected only candidate-A validation IDs")
    units, rf = load_units(manifest, cases, reference)
    rois = [r for r in read_csv(roi_path) if r["landcover_proxy"] == "apparent_open_water"]
    target = evaluate_scores("rf65", rf, .65, units, cases, rois)[0]["fn_m2"]
    positive_weights = np.concatenate([area[y & valid] for y, valid, area in units.values()])
    output.mkdir(parents=True, exist_ok=False)
    rngs = {s: np.random.default_rng(s) for s in SEEDS}
    samples = {s: [] for s in SEEDS}
    scores = {}
    input_qc = []
    with ExitStack() as stack:
        atlas_sources = [stack.enter_context(rasterio.open(path)) for path in sorted(atlas.glob("*N27*_Map.tif"))]
        groups = open_environment(stack, raw, prepared, "attachment")
        for sid in [*train, *units]:
            x, y, valid, _, profile = load(manifest[sid], metadata[sid])
            cover = align_atlas(profile, atlas_sources)
            layers = environment(profile, groups)
            matrix = feature_matrix(x, cover, layers, valid)
            part = split[sid]["split"]
            usable = np.isfinite(layers[:, valid])
            input_qc.extend({"sample_id": sid, "split": part, "feature": name, "valid_pixels": int(ok.sum()),
                             "total_image_valid_pixels": int(valid.sum())}
                            for name, ok in zip(EXTRA, usable, strict=True))
            if part == "train":
                truth = y[valid]
                for seed, rng in rngs.items():
                    idx = rng.choice(len(truth), min(len(truth), 2000), replace=False)
                    samples[seed].append((matrix[idx], truth[idx]))
            else:
                if not np.array_equal(valid, units[sid][1]):
                    raise ValueError(f"Valid mask differs on {sid}")
                scores[sid] = matrix
    write_csv(output / "input_coverage.csv", input_qc)
    for key in EXTRA:
        total = sum(r["valid_pixels"] for r in input_qc if r["feature"] == key)
        if total == 0:
            raise ValueError(f"Environmental feature missing everywhere: {key}")
    print(f"Aligned environmental layers for {len(train)} train blocks and {len(units)} validation blocks", flush=True)

    result = []
    for seed in SEEDS:
        entries = samples.pop(seed)
        x, y = (np.concatenate(c) for c in zip(*entries))
        weights = {0: float(len(y) / (2 * (~y).sum())), 1: float(len(y) / (2 * y.sum()))}
        for arm in selected:
            names = DESIGN[arm]
            cols = [ALL.index(name) for name in names]
            model = flood_model(x[:, cols], y, weights)
            path = output / f"{seed}_{arm}.joblib"
            joblib.dump({"model": model, "features": names}, path, compress=3)
            values = {}
            for sid, (_, valid, _) in units.items():
                z = np.full(valid.shape, np.nan, dtype="float32")
                z[valid] = model.predict_proba(scores[sid][:, cols])[:, 1]
                values[sid] = z
            rows = compare_at_target(arm, values, units, cases, rois, positive_weights, target)
            result.extend({"seed": seed, **row, "matched_fn_relative_gap": (rows[0]["fn_m2"] - target) / target}
                          for row in rows)
            print(f"{seed} {arm}: FP {rows[0]['fp_m2']/1e6:.3f}, MAE {rows[0]['mean_absolute_area_error_m2']/1e6:.4f}", flush=True)
    write_csv(output / "validation_metrics.csv", result)

    focus = Path("data/processed/remote_sensing/earth_search/S2C_49QCF_20260703_0_L2A/"
                 "S2C_49QCF_20260703_0_L2A_red.tif")
    with rasterio.open(focus) as grid, ExitStack() as stack:
        static = environment(grid.profile, open_environment(stack, raw, prepared, "hengzhou"))
        write_tif(output / "hengzhou_environment_10m_grid.tif", static, grid.crs, grid.transform, EXTRA)
    (output / "run.json").write_text(json.dumps({
        "status": "COMPLETE", "test_read": False, "flood_validation_scope": "official attachment only",
        "hengzhou_status": "STATIC_INPUT_ALIGNED_NO_EVENT_SAR", "seeds": SEEDS,
        "features": {arm: DESIGN[arm] for arm in selected},
        "train_tiles": len(train), "val_tiles": len(units), "target_fn_m2": target,
        "split_sha256": digest(split_path), "code_sha256": digest(Path(__file__)),
        "atlas_sha256": {str(p): digest(p) for p in sorted(atlas.glob("*N27*_Map.tif"))},
        "environment_preparation_sha256": digest(prepared / "complete.json"),
    }, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("audit", "split", "cases", "reference", "rois", "archive", "atlas", "raw", "prepared", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--arms", nargs="+", choices=DESIGN, default=PRIMARY_ARMS)
    a = parser.parse_args()
    run(a.audit, a.split, a.cases, a.reference, a.rois, a.archive, a.atlas, a.raw, a.prepared, a.output, a.arms)
