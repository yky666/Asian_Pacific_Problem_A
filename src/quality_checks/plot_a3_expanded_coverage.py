"""Verify and plot the archived A3 peripheral coverage and water-change layers."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import rasterio


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/a3_hengzhou_expanded_v1"
COLORS = ["#ffffff", "#dce1e4", "#fcfdfd", "#7aa4b6", "#046a9c"]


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

    coverage = np.where(frame, np.where(valid, 3, 1), 0)
    inundation = np.where(frame, np.where(valid, np.where(new, 4, 2), 1), 0)
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.78), sharex=True, sharey=True)
    for ax, image, title in zip(axes, (coverage, inundation),
                                ("A  |  Common radar support", "B  |  Central scenario"), strict=True):
        ax.imshow(image, cmap=ListedColormap(COLORS), extent=extent, interpolation="nearest", vmin=0, vmax=4)
        ax.contour(core.astype("uint8"), [.5], colors="#673f77", linestyles="--", linewidths=1.1,
                   extent=extent, origin="upper")
        ax.set_title(title, loc="left", fontweight="bold", fontsize=11)
        ax.set_xlabel("UTM 49N easting (km)")
        ax.tick_params(labelsize=9)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("UTM 49N northing (km)")
    axes[1].annotate("N", xy=(.94,.92), xytext=(.94,.81), xycoords="axes fraction", ha="center",
                     arrowprops={"arrowstyle":"->","color":"#20323d"}, color="#20323d", fontsize=9)
    axes[0].plot([], [], "--", color="#673f77", label="Liulan planning box")
    handles = [
        axes[0].lines[0], Patch(color=COLORS[1], label="Excluded / no support"),
        Patch(color=COLORS[3], label="Common radar support"),
        Patch(color=COLORS[4], label="Estimated new inundation"),
        Patch(facecolor=COLORS[2], edgecolor="#dce1e4", label="Supported, no new inundation"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8,
               bbox_to_anchor=(.52,.005))
    fig.subplots_adjust(left=.10, right=.99, top=.90, bottom=.25, wspace=.13)
    fig.savefig(ROOT/"paper/figures/a3_expanded_coverage.png", dpi=320, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
