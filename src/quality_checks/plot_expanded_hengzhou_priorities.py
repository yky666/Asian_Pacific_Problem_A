"""Show new flood, uncertain coverage and scenario-specific rescue priority."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import patheffects
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle
import matplotlib.pyplot as plt
import numpy as np
import rasterio

from plot_flood_rescue_overlay import CASES, project


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/a4_a5_hengzhou_expanded_v1"


def main():
    with (RUN/"a4_grids_1000m.csv").open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream))
    evidence = json.loads((RUN/"scope_comparison.json").read_bytes())
    colors = ["#ffffff", "#dce0e3", "#f7f9fa", "#217da0"]
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.75), sharex=True, sharey=True)
    with rasterio.open(ROOT/"runs/a3_hengzhou_expanded_v1/expanded_masks.tif") as ds:
        band = lambda key: ds.read(ds.descriptions.index(key)+1) == 1
        domain, core = band("domain"), band("core_domain")
        bounds = ds.bounds
        extent = (bounds.left/1000, bounds.right/1000, bounds.bottom/1000, bounds.top/1000)
        for ax, case in zip(axes, CASES, strict=True):
            valid, flood = band(f"{case}_valid"), band(f"{case}_new")
            image = np.where(domain, np.where(valid, np.where(flood, 3, 2), 1), 0)
            ax.imshow(image, extent=extent, interpolation="nearest", cmap=ListedColormap(colors), vmin=0, vmax=3)
            ax.contour(core.astype("uint8"), [.5], extent=extent, origin="upper", colors="#4a5560",
                       linestyles="--", linewidths=.8)
            path = RUN / f"a4_s1d_{case}_consensus_exposure_v1/road_intersections.geojson"
            roads = []
            for item in json.loads(path.read_bytes())["features"]:
                geom = item["geometry"]
                coords = geom["coordinates"]
                roads.extend(project(line) for line in ([coords] if geom["type"] == "LineString" else coords))
            ax.add_collection(LineCollection(roads, colors="#bc4a26", linewidths=.9))
            top = [r for r in records if r["scenario"] == case and r["priority_rank"]
                   and int(r["priority_rank"]) <= 10]
            assert {r["unit_id"] for r in top} == set(evidence["expanded_top10_keys"][case])
            exp = next(r for r in evidence["comparison"] if r["scope"] == "expanded" and r["scenario"] == case)
            np.testing.assert_allclose(sum(np.linalg.norm(np.diff(line, axis=0), axis=1).sum()
                                           for line in roads), exp["road_flood_km"], rtol=0, atol=1e-5)
            for row in top:
                x, y = map(int, row["unit_id"].split("_")[-2:])
                ax.add_patch(Rectangle((x, y), 1, 1, ec="#493865", fill=False, lw=.85))
                ax.text(x+.5, y+.5, row["priority_rank"], va="center", ha="center", fontsize=8,
                        color="#493865", fontweight="bold",
                        path_effects=[patheffects.withStroke(linewidth=1.4, foreground="white")])
            ax.set_title(case.title(), fontsize=12, loc="left", fontweight="bold", pad=15)
            ax.text(0, 1.015, f'{exp["supported_people"]:,.0f} supported residents  |  {exp["road_flood_km"]:.1f} km road',
                    transform=ax.transAxes, fontsize=8, color="#43515b")
            ax.set_xticks([315, 320, 325, 330])
            ax.set_yticks([2530, 2535, 2540, 2545])
            ax.tick_params(labelsize=8)
            ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("UTM 49N northing (km)", fontsize=9)
    axes[1].set_xlabel("UTM 49N easting (km)", fontsize=9, labelpad=2)
    legend = [
        Patch(fc=colors[1], label="Unknown flood status"),
        Patch(fc=colors[3], label="Estimated new inundation"),
        Patch(fc="#bc4a26", label="Road overlap"),
        Patch(ec="#493865", fc="none", label="Top-ten grid and rank"),
        Patch(ec="#4a5560", fc="none", linestyle="--", label="Original Liulan box"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(.52,.01))
    fig.subplots_adjust(left=.075, right=.985, top=.84, bottom=.26, wspace=.11)
    fig.savefig(ROOT/"paper/figures/a4_expanded_priorities.png", dpi=330, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
