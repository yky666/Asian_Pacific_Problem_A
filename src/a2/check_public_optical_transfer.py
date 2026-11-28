"""Run the frozen A2 optical evidence component on verified public Sentinel-2 windows."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from scipy.ndimage import gaussian_filter

from prepare_dark_water_study import render
from water_evidence import water_inputs


ASSETS = ("red", "green", "blue", "nir", "swir16", "scl")


def read_scene(qc):
    row = json.loads(qc.read_bytes())["rows"][0]
    with rasterio.open(Path(row["assets"]["red"]["file"].replace("\\", "/"))) as ds:
        profile = ds.profile
        grid = ds.crs, ds.shape, ds.transform
    assets, metadata = {}, {}
    for band in ASSETS:
        entry = row["assets"][band]
        path = Path(entry["file"].replace("\\", "/"))
        with rasterio.open(path) as ds:
            physical = entry["asset_raster_bands"][0] if band != "scl" else {}
            value = ds.read(1, masked=True).astype("float32").filled(np.nan)
            if band != "scl":
                value = value * physical["scale"] + physical["offset"]
            native = ds.crs, ds.shape, ds.transform
            same = native == grid
            if not same:
                projected = np.full(grid[1], np.nan, dtype="float32")
                reproject(value, projected, src_transform=ds.transform, src_crs=ds.crs, src_nodata=np.nan,
                          dst_transform=grid[2], dst_crs=grid[0], dst_nodata=np.nan,
                          resampling=Resampling.nearest if band == "scl" else Resampling.bilinear)
                value = projected
            assets[band] = value
            metadata[band] = {"file": str(path), "native_crs": str(native[0]), "native_shape": native[1],
                              "native_resolution": ds.res, "native_transform": list(native[2])[:6],
                              "exact_native_rgb_grid": same, "stac_scale": physical.get("scale"),
                              "stac_offset": physical.get("offset"), "valid_pixels": int(np.isfinite(value).sum())}
    rgb = np.stack([assets[b] for b in ASSETS[:3]])
    clear = np.isin(assets["scl"], [4, 5, 6]) & np.isfinite(rgb).all(axis=0)
    return {"id": row["scene_id"], "utc": row["utc"], "rgb": rgb, "scl": assets["scl"], "clear": clear,
            "profile": profile, "grid": grid, "assets": metadata}


def registration(first, second):
    if first["grid"] != second["grid"]:
        raise ValueError("Acquired optical windows differ on their reference grid")
    first_green, second_green = (scene["rgb"][1] for scene in (first, second))
    high = [np.nan_to_num(img) - gaussian_filter(np.nan_to_num(img), 2) for img in (first_green, second_green)]
    same_land = [np.isin(scene["scl"], [4, 5]) & scene["clear"] for scene in (first, second)]
    h, w = same_land[0].shape
    accepted = []
    offsets = np.arange(-3, 4)
    for r in range(3, h - 99, 96):
        for c in range(3, w - 99, 96):
            focal = np.s_[r:r+96, c:c+96]
            if (same_land[0][focal] & same_land[1][focal]).mean() < .45:
                continue
            candidates = []
            for dr in offsets:
                for dc in offsets:
                    shifted = np.s_[r+dr:r+dr+96, c+dc:c+dc+96]
                    usable = same_land[0][focal] & same_land[1][shifted]
                    if usable.mean() < .4:
                        continue
                    a, b = high[0][focal][usable], high[1][shifted][usable]
                    if min(a.std(), b.std()) < .001:
                        continue
                    score = float(np.corrcoef(a, b)[0, 1])
                    candidates.append((score, int(dr), int(dc)))
            if candidates:
                correlation, dr, dc = max(candidates)
                if correlation >= .4 and max(abs(dr), abs(dc)) < 3:
                    accepted.append([r, c, dr, dc, correlation])
    return {"exact_equal_rgb_grid": True, "pixel_size_m": list(first["profile"]["transform"])[0],
            "common_clear_fraction": float((first["clear"] & second["clear"]).mean()),
            "accepted_96px_land_windows": len(accepted),
            "median_row_col_shift_pixels": np.median(np.asarray(accepted)[:, 2:4], axis=0).tolist() if accepted else None,
            "median_correlation": float(np.median(np.asarray(accepted)[:, 4])) if accepted else None,
            "definition": "Local integer normalized cross-correlation of high-pass green in clear SCL land",
            "accepted_windows": accepted}


def evidence_map(scene, old, new, saturation):
    rgb01 = np.clip(scene["rgb"] / saturation, 0, 1)
    valid = scene["clear"]
    rgb01 = np.where(valid, rgb01, 0)
    h, w = valid.shape
    sum_scores = np.zeros((6, h, w), dtype="float32")
    count = np.zeros((h, w), dtype="uint8")
    for r in sorted({*range(0, h - 255, 192), h-256}):
        for c in sorted({*range(0, w - 255, 192), w-256}):
            window = np.s_[r:r+256, c:c+256]
            clear = valid[window]
            if not clear.any():
                continue
            rgb = rgb01[:, window[0], window[1]]
            tensor = np.zeros((8, 256, 256), dtype="float32")
            tensor[:3], tensor[7] = rgb, clear
            scores = np.concatenate((water_inputs(old, rgb * 255, clear), render(new, tensor)))
            sum_scores[:, window[0], window[1]] += scores
            count[window] += clear
    if np.any(valid & (count == 0)):
        raise ValueError("Missed clear optical pixels during tiled inference")
    return np.where(valid, sum_scores / np.maximum(count, 1), np.nan)


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    scenes = [read_scene(Path(f"logs/download/earth_search_{date}_v1/window_qc.json"))
              for date in ("june3", "july3")]
    alignment = registration(*scenes)
    old = joblib.load("runs/a2_research_water_cache_v1/water_evidence.joblib")
    new = joblib.load("runs/a2_dark_water_v1/frozen_prior.joblib")
    rows = []
    for scene in scenes:
        proxy = (scene["scl"] == 6) & scene["clear"]
        runs = []
        for maximum in (.3, .5):
            scores = evidence_map(scene, old, new, maximum)
            metrics = {}
            for index, version in ((0, "old"), (3, "new")):
                label = scores[index] >= .5
                union = (label | proxy).sum()
                metrics[version] = {"score_ge_0p5_pixels": int(label.sum()),
                                    "scl_water_same_image_overlap_iou": float((label & proxy).sum() / union) if union else None}
            if maximum == .3:
                profile = {**scene["profile"], "count": 6, "dtype": "float32", "nodata": np.nan, "compress": "deflate"}
                tif = out / f"{scene['id']}_optical_priors.tif"
                with rasterio.open(tif, "w", **profile) as dest:
                    dest.write(scores)
                    dest.descriptions = tuple(f"{v}_{band}" for v in ("old", "new")
                                              for band in ("water", "interior", "shoreline"))
                    dest.update_tags(scope="Pre-event optical component only", reflectance_saturation=".30")
            runs.append({"reflectance_at_rgb_white": maximum, "metrics": metrics})
        rows.append({"id": scene["id"], "utc": scene["utc"], "assets": scene["assets"],
                     "clear_fraction_on_rgb_grid": float(scene["clear"].mean()), "scl_water_proxy_pixels": int(proxy.sum()),
                     "settings": runs})
    (out / "report.json").write_text(json.dumps({
        "status": "OPTICAL_COMPONENT_TESTED", "full_a2_event_inference": "BLOCKED_NO_VERIFIED_EVENT_SAR",
        "sar_radiometry": "Attachment GF3 HH-name uint8 product, physical calibration and transfer mapping unknown",
        "rgb_encoding": "STAC reflectance = DN*scale+offset; clip reflectance divided by a fixed display white",
        "interpretation": "Sentinel-2 SCL class 6 is a same-sensor comparison, not independent reference truth",
        "optical_registration": alignment, "scenes": rows,
    }, indent=2), encoding="utf-8")
    print("Processed both Sentinel-2 windows with archived and revised A2 optical evidence", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    main(p.parse_args().output)
