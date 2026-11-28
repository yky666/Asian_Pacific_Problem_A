"""Prepare dated Sentinel-2 RGB and native GF3B DN on the shared Hengzhou grid."""

import argparse
import json
from math import ceil, floor
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling, transform_bounds
from rasterio.windows import from_bounds, Window
from scipy.ndimage import gaussian_filter, gaussian_gradient_magnitude


def project(src, values, profile, nearest=False, transform=None, nodata=None):
    out = np.full((profile["height"], profile["width"]), np.nan, dtype="float32")
    reproject(values, out, src_transform=transform or src.transform, src_crs=src.crs,
              src_nodata=nodata, dst_transform=profile["transform"], dst_crs=profile["crs"],
              dst_nodata=np.nan, resampling=Resampling.nearest if nearest else Resampling.bilinear)
    return out


def read_optical(path, profile):
    with rasterio.open(path) as src:
        values = src.read(1, masked=True).astype("float32").filled(np.nan)
        is_scl = src.descriptions[0] == "scl"
        if not is_scl:
            if src.scales[0] == 1:
                raise ValueError(f"Missing reflectance scale for {path}")
            values = values * src.scales[0] + src.offsets[0]
        return project(src, values, profile, nearest=is_scl, nodata=np.nan)


def read_sar(path, bbox, profile):
    with rasterio.open(path) as src:
        native = transform_bounds("EPSG:4326", src.crs, *bbox, densify_pts=21)
        w = from_bounds(*native, src.transform)
        request = Window(floor(w.col_off)-3, floor(w.row_off)-3, ceil(w.width)+7, ceil(w.height)+7)
        win = request.intersection(Window(0, 0, src.width, src.height))
        data = src.read(1, window=win)
        return project(src, data, profile, transform=src.window_transform(win), nodata=0)


def shifts(rgb, hh, supported, scl, dates):
    """Screen cross-modal alignment with clear-land gradient displacement."""
    features = (np.nanmean(np.nan_to_num(rgb), axis=0), np.log1p(np.nan_to_num(hh)))
    ref, radar = [gaussian_gradient_magnitude(data, 1.2) for data in features]
    stable = supported & np.isin(scl, (4, 5))
    h, w = stable.shape
    candidates = []
    for r in range(5, h-100, 96):
        for c in range(5, w-100, 96):
            source = np.s_[r:r+96, c:c+96]
            valid = stable[source]
            if valid.mean() < .88 or len(np.unique(dates[source][valid])) != 1:
                continue
            a = ref[source][valid]
            if a.std() == 0:
                continue
            scores = []
            for dy in range(-4, 5):
                for dx in range(-4, 5):
                    b = radar[r+dy:r+dy+96, c+dx:c+dx+96][valid]
                    if b.std() > 0:
                        scores.append((float(np.corrcoef(a, b)[0, 1]), dy, dx))
            if not scores:
                continue
            best = max(scores)
            if all(abs(v) < 4 for v in best[1:]) and best[0] >= .18:
                candidates.append({"row": r, "col": c, "correlation": best[0], "dy_dx_pixels": list(best[1:])})
    offsets = np.asarray([row["dy_dx_pixels"] for row in candidates])
    median = np.median(offsets, axis=0).tolist() if len(offsets) else None
    return {"method": "96-pixel clear-land single-date gradient screen, search ±4 10 m pixels",
            "accepted_windows": candidates, "median_dy_dx_pixels": median,
            "screen_only": True, "additional_shift_applied": False}


def run(raw, out):
    reference = Path("results/a3/gf3b_coverage_v1")
    scene_meta = json.loads((reference/"staged_optical_coverage.json").read_bytes())["scenes"]
    settings = json.loads(Path("configs/data/hengzhou.json").read_bytes())
    with rasterio.open(reference/"hh_support_10m.tif") as ds:
        frame = ds.read(2) != 255
        profile = ds.profile.copy()
    event, = raw.glob("*20260707*HH*.tiff")
    hh = read_sar(event, settings["reservoir_search_bbox"], profile)
    rgb = np.full((3, *frame.shape), np.nan, dtype="float32")
    dates = np.zeros_like(frame, dtype="uint8")
    scl = np.zeros_like(frame, dtype="uint8")
    for row in scene_meta:
        path = Path(row["file"])
        scene_class = read_optical(path, profile)
        allowed = frame & (dates == 0) & np.isin(scene_class, (4, 5, 6))
        bands = np.stack([read_optical(path.with_name(path.name.replace("_scl.tif", f"_{b}.tif")), profile)
                          for b in ("red", "green", "blue")])
        accepted = allowed & np.isfinite(bands).all(axis=0)
        rgb[:, accepted], scl[accepted], dates[accepted] = bands[:, accepted], scene_class[accepted], row["index"]
    valid = frame & (dates > 0) & np.isfinite(hh)
    if not valid.any():
        raise ValueError("No common valid coverage")
    out.mkdir(parents=True, exist_ok=False)
    with rasterio.open(out/"input_grid.tif", "w", **{**profile, "count": 8, "dtype": "float32",
                                                     "nodata": np.nan}) as dest:
        dest.write(np.concatenate((rgb, np.stack((hh, dates, scl, frame, valid)))).astype("float32"))
        dest.descriptions = ("red_reflectance", "green_reflectance", "blue_reflectance", "event_hh_dn",
                             "pre_scene_index", "pre_scl", "aoi", "common_valid")
    report = {"scenes": scene_meta, "event_source": event.as_posix(), "aoi_pixels": int(frame.sum()),
              "common_valid_pixels": int(valid.sum()), "pixel_area_m2": 100,
              "event_sar_coverage_pixels": int((frame & np.isfinite(hh)).sum()),
              "common_by_date": {str(r["index"]): int(((dates == r["index"]) & valid).sum()) for r in scene_meta},
              "registration": shifts(rgb, hh, valid, scl, dates)}
    (out/"grid_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "scenes"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sar", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.sar, args.output)
