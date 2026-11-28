"""Check the nonzero HH support in the candidate AOI on a common 10 m grid."""

import argparse
import json
from math import floor, ceil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling, transform_geom, transform_bounds
from rasterio.windows import from_bounds, Window
from shapely.geometry import mapping, shape, box


TARGET_CRS = "EPSG:32649"
PIXEL_M = 10


def load_hh(path, focus, target_shape, grid):
    with rasterio.open(path) as src:
        bounds = transform_bounds("EPSG:4326", src.crs, *focus.bounds, densify_pts=21)
        raw = from_bounds(*bounds, src.transform)
        win = Window(floor(raw.col_off) - 3, floor(raw.row_off) - 3,
                     ceil(raw.width) + 7, ceil(raw.height) + 7)
        win = win.intersection(Window(0, 0, src.width, src.height))
        values = np.zeros(target_shape, dtype="uint16")
        reproject(src.read(1, window=win), values, src_transform=src.window_transform(win),
                  src_crs=src.crs, dst_transform=grid, dst_crs=TARGET_CRS,
                  src_nodata=0, dst_nodata=0, resampling=Resampling.nearest)
        metadata = {"file": path.as_posix(), "shape": src.shape, "crs": src.crs.to_wkt(),
                    "header_nodata": src.nodata, "pixel_spacing_m": src.res}
    return values, metadata


def plot(output, frame, grid, images, coverage):
    for font in (Path("C:/Windows/Fonts/msyh.ttc"), Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")):
        if font.exists():
            font_manager.fontManager.addfont(font)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
            break
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.4))
    fig.subplots_adjust(left=.06, right=.99, bottom=.19, top=.82, wspace=.28)
    fig.suptitle("六蓝候选区 · HH 像元与两期共同覆盖", fontsize=18, weight="bold", y=.966)
    height, width = frame.shape
    extent = (grid.c / 1000, (grid.c + width * PIXEL_M) / 1000,
              (grid.f - height * PIXEL_M) / 1000, grid.f / 1000)
    for ax, values, title in zip(axes[:2], images, ("6 月 3 日灾前", "7 月 7 日灾中")):
        valid = (values > 0) & frame
        gray = np.ma.masked_where(~valid, np.log1p(values))
        lo, hi = np.percentile(gray.compressed(), (2, 98))
        ax.imshow(gray, cmap="gray", vmin=lo, vmax=hi, extent=extent, interpolation="nearest")
        ax.set_title(f"{title} · {valid.sum() / frame.sum():.1%} 有数据", fontsize=11)
    pre, post = images
    colored = np.where(frame, (pre > 0).astype(int) + 2 * (post > 0).astype(int), np.nan)
    colors = ["#dedfdf", "#3c78ac", "#cd703d", "#306954"]
    axes[2].imshow(colored, cmap=ListedColormap(colors), vmin=-.5, vmax=3.5,
                   extent=extent, interpolation="nearest")
    axes[2].set_title(f"共同覆盖 · {coverage:.1%}", fontsize=11)
    axes[2].legend(handles=[Patch(color=colors[2], label="仅灾中"), Patch(color=colors[3], label="两期均有")],
                   loc="lower left", fontsize=9)
    for ax in axes:
        ax.set_xlabel("UTM 东向（km）")
    axes[0].set_ylabel("UTM 北向（km）")
    fig.text(.5, .06, "灰度为各景 log(1 + DN) 显示拉伸。颜色代表数据覆盖，未用于识别淹没。",
             ha="center", fontsize=9)
    fig.savefig(output / "gf3b_hh_support.png", dpi=200)
    plt.close(fig)


def audit(data, output):
    settings = json.loads(Path("configs/data/hengzhou.json").read_bytes())
    focus = box(*settings["reservoir_search_bbox"])
    metric = shape(transform_geom("EPSG:4326", TARGET_CRS, mapping(focus)))
    left, bottom, right, top = metric.bounds
    x0, y1 = PIXEL_M * floor(left / PIXEL_M), PIXEL_M * ceil(top / PIXEL_M)
    width, height = ceil((right - x0) / PIXEL_M), ceil((y1 - bottom) / PIXEL_M)
    grid = from_origin(x0, y1, PIXEL_M, PIXEL_M)
    frame = geometry_mask([mapping(metric)], (height, width), grid, invert=True)
    files, images = [], []
    for date in ("20260603", "20260707"):
        path, = data.glob(f"*{date}*HH*.tiff")
        values, metadata = load_hh(path, focus, frame.shape, grid)
        images.append(values)
        files.append({**metadata, "nonzero_pixels": int(((values > 0) & frame).sum())})
    pre, post = images
    masks = (pre > 0, post > 0, (pre > 0) & (post > 0))
    total = int(frame.sum())
    joint = int((masks[2] & frame).sum())
    stats = {"method": "Nearest sample on EPSG:32649; DN > 0 support proxy; no calibration or registration test",
             "frame_pixels": total, "pixel_area_m2": PIXEL_M**2, "files": files, "joint_nonzero": joint,
             "joint_fraction": joint / total, "joint_km2": joint * PIXEL_M**2 / 1e6}
    output.mkdir(parents=True, exist_ok=True)
    (output / "hh_pixel_support.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    with rasterio.open(output / "hh_support_10m.tif", "w", driver="GTiff", width=width, height=height, count=3,
                       dtype="uint8", transform=grid, crs=TARGET_CRS, nodata=255, compress="deflate") as dst:
        for band, (mask, name) in enumerate(zip(masks, ("pre_nonzero", "post_nonzero", "joint_nonzero")), 1):
            dst.write(np.where(frame, mask, 255).astype("uint8"), band)
            dst.set_band_description(band, name)
    plot(output, frame, grid, images, stats["joint_fraction"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hh_directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit(args.hh_directory, args.output)
