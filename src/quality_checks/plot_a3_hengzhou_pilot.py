"""Draw dated optical coverage and frozen-model sensitivity on the Hengzhou grid."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import rasterio


def plot(grid, run, output, second_run=None):
    sources = json.loads((grid/"grid_report.json").read_bytes())["scenes"]
    with rasterio.open(grid/"input_grid.tif") as ds:
        hh, sel, frame, valid = ds.read((4, 5, 7, 8))
        bounds = ds.bounds
    with rasterio.open(run/"data_and_agreement.tif") as ds:
        votes = ds.read(3)
    for font in (Path("C:/Windows/Fonts/msyh.ttc"), Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")):
        if font.exists():
            font_manager.fontManager.addfont(font)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
            break
    frame, valid = frame == 1, valid == 1
    scenarios = 4
    if second_run:
        with rasterio.open(second_run/"data_and_agreement.tif") as ds:
            second = ds.read(3)
        valid &= second <= 4
        votes = votes.astype("uint16") + second
        scenarios += 4
    scenario_label = "八种" if second_run else "四种"
    extent = tuple(x/1000 for x in (bounds.left, bounds.right, bounds.bottom, bounds.top))
    date_colors = ["#777f87", "#125a68", "#2e7d75", "#519f82", "#95af6e", "#d3ad58", "#aa794b"]
    flood_colors = ["#777f87", "#efab54", "#007989"]
    seq = np.where(frame, np.where(valid, sel, 0), np.nan)
    state = np.where(frame, np.where(valid, np.where(votes == scenarios, 2, np.where(votes > 0, 1, np.nan)), 0), np.nan)
    radar = np.where(frame, np.log1p(hh), np.nan)
    low, high = np.nanpercentile(radar, [2, 98])
    fig, (pre, flood) = plt.subplots(1, 2, figsize=(11, 7.1), facecolor="#ffffff")
    fig.subplots_adjust(left=.13, right=.97, top=.82, bottom=.225, wspace=.26)
    fig.suptitle("横州六蓝水库 · 新增淹没迁移试跑", x=.075, y=.965, ha="left", fontsize=21, weight="bold")
    fig.text(.075,.91,"灾中观测 2026 年 7 月 7 日 GF3B HH · 六期灾前 Sentinel‑2 按最近清晰日期填补",
             color="#43525e",fontsize=10)
    pre.imshow(seq, extent=extent, cmap=ListedColormap(date_colors), vmin=-.5, vmax=6.5, interpolation="nearest")
    flood.imshow(radar, extent=extent, cmap="Greys", vmin=low, vmax=high, alpha=.44, interpolation="nearest")
    flood.imshow(state, extent=extent, cmap=ListedColormap(flood_colors), vmin=-.5, vmax=2.5,
                 interpolation="nearest")
    missing = int((frame & ~valid).sum())/10000
    pre.set_title(f"灾前选景与缺测 · 缺测 {missing:.2f} km²", fontsize=11, loc="left", pad=8)
    flood.set_title(f"冻结 P1 · {scenario_label}设置的判定一致性", fontsize=11, loc="left", pad=8)
    for ax in (pre,flood):
        ax.set(xlabel="UTM 东向（km）", ylabel="UTM 北向（km）")
        ax.tick_params(labelsize=9)
    date_labels = ["缺测"] + [Path(row["file"]).stem.split("_")[2][4:6] + "/" +
                            Path(row["file"]).stem.split("_")[2][6:8] for row in sources]
    pre.legend(handles=[Patch(color=color,label=label) for color,label in zip(date_colors,date_labels)],
               loc="upper center",bbox_to_anchor=(.5,-.155),frameon=False,ncol=4,fontsize=8)
    flood.legend(handles=[Patch(color=color,label=label) for color,label in zip(
        flood_colors,["缺测","部分设置阳性",f"{scenario_label}设置均阳性"])], loc="upper center",bbox_to_anchor=(.5,-.155),
        frameon=False,ncol=2,fontsize=8)
    fig.text(.075,.057,"来源  NCDC GF3B、Copernicus Sentinel‑2、APMCM 附件训练的 A2 P1 检查点。",
             fontsize=9,color="#43525e")
    fig.text(.075,.029,"候选范围随输入转换而变，尚无横州参考标签和光学–SAR 地面控制点。",fontsize=9,color="#43525e")
    fig.savefig(output,dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for param in ("grid", "run", "output"):
        parser.add_argument(param, type=Path)
    parser.add_argument("--second-run", type=Path)
    a = parser.parse_args()
    plot(a.grid,a.run,a.output,a.second_run)
