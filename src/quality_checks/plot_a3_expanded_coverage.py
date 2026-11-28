"""Verify and plot the archived A3 peripheral coverage and water-change layers."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import rasterio


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/a3_hengzhou_expanded_v1"
COLORS = ["#ffffff", "#e1e5e7", "#f7f9fa", "#296789", "#65ae9c", "#cb6c35"]


def main():
    report = json.loads((RUN/"coverage.json").read_bytes())
    with rasterio.open(RUN/"expanded_masks.tif") as ds:
        def band(name):
            return ds.read(ds.descriptions.index(name)+1) == 1

        frame, core = band("domain"), band("core_domain")
        valid = band("central_valid")
        new = band("central_new")
        for case, records in report["scenarios"].items():
            valid_case = band(f"{case}_valid")
            assert np.array_equal(valid, valid_case)
            for scope, mask in (("additional", ~core), ("extended", frame)):
                values = records[scope]
                for name, metric in (("valid", "valid_km2"), ("w0", "initial_water_km2"),
                                     ("w1", "event_water_km2"), ("new", "new_km2"),
                                     ("receded", "receded_km2")):
                    np.testing.assert_allclose(np.count_nonzero(band(f"{case}_{name}") & mask)/10000,
                                               values[metric], atol=1e-8, rtol=0)
                np.testing.assert_allclose(values["new_km2"]-values["receded_km2"], values["net_km2"],
                                           atol=1e-8, rtol=0)
        left, bottom, right, top = ds.bounds
        extent = (left/1000, right/1000, bottom/1000, top/1000)

    coverage = np.where(frame, np.where(valid, np.where(core,3,4), 1), 0)
    inundation = np.where(frame, np.where(valid, np.where(new,np.where(core,3,5),2),1),0)
    area = lambda cells: np.count_nonzero(cells)/10000
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.58), sharex=True, sharey=True)
    layers = (
        (coverage,"A  |  Common radar coverage",
         f"{area(valid & core):.2f} inside + {area(valid & ~core):.2f} outside = {area(valid):.2f} km²"),
        (inundation,"B  |  New inundation (central)",
         f"{area(new & core):.2f} inside + {area(new & ~core):.2f} outside = {area(new):.2f} km²"),
    )
    for ax, (layer, title, subtitle) in zip(axes, layers, strict=True):
        ax.imshow(layer,cmap=ListedColormap(COLORS),extent=extent,interpolation="nearest",vmin=0,vmax=5)
        ax.contour(frame.astype("uint8"),[.5],colors="#273d49",linewidths=.65,extent=extent,origin="upper")
        ax.contour(core.astype("uint8"),[.5],colors="#673f77",linestyles="--",linewidths=1.05,extent=extent,origin="upper")
        ax.set_title(title,loc="left",fontweight="bold",fontsize=10,pad=14)
        ax.text(0,1.015,subtitle,transform=ax.transAxes,fontsize=8,color="#283e4c")
        ax.set_xlabel("UTM 49N easting (km)",fontsize=9,labelpad=2)
        ax.set_xticks([315,320,325,330])
        ax.tick_params(labelsize=8)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("UTM 49N northing (km)",fontsize=9)
    axes[1].annotate("N", xy=(.94,.92), xytext=(.94,.81), xycoords="axes fraction", ha="center",
                     arrowprops={"arrowstyle":"->","color":"#20323d"}, color="#20323d", fontsize=9)
    handles = [
        Line2D([],[],ls="--",color="#673f77",label="Original Liulan box"),
        Line2D([],[],color="#273d49",label="Expanded boundary"),
        Patch(color=COLORS[3],label="Coverage (A) / flood (B) in original box"),
        Patch(color=COLORS[4],label="Added common support (A)"),
        Patch(color=COLORS[5],label="Added new inundation (B)"),
        Patch(color=COLORS[1],label="Excluded / unknown flood status"),
    ]
    fig.legend(handles=handles,loc="lower center",ncol=3,frameon=False,fontsize=7.3,
               bbox_to_anchor=(.50,.006),columnspacing=1.2)
    fig.subplots_adjust(left=.10,right=.99,top=.82,bottom=.25,wspace=.13)
    fig.savefig(ROOT/"paper/figures/a3_expanded_coverage.png", dpi=320, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
