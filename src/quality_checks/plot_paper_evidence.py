"""Render manuscript figures from the archived experiment tables and project chain."""

import csv
import json
from pathlib import Path
import zipfile

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch, Rectangle, FancyArrowPatch
import numpy as np
import rasterio


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper" / "figures"


def grid_map():
    source = ROOT / "runs/a4_a5_hengzhou_scenarios_v1/a4_grids_1000m.csv"
    with source.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    cases = ("strict", "central", "broad")
    cmap = ListedColormap(["#dbe2e6", "#d6eeef", "#77bfc3", "#327c9b", "#16435f"])
    norm = BoundaryNorm([-.5, .5, 1.5, 2.5, 3.5, 4.5], cmap.N)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), sharex=True, sharey=True)
    for case, ax in zip(cases, axes, strict=True):
        current = [r for r in rows if r["scenario"] == case]
        assert len(current) == 117
        for r in current:
            e, n = map(int, r["unit_id"].rsplit("_", 2)[1:])
            grade = int(r["grade"]) if r["grade"] else 0
            ax.add_patch(Rectangle((e, n), 1, 1, facecolor=cmap(norm(grade)),
                                   edgecolor="white", linewidth=.48))
            if r["priority_rank"] and int(r["priority_rank"]) <= 10:
                ax.scatter(e+.5, n+.5, marker="o", s=22, facecolor="#f5b443",
                           edgecolor="#2b2b2b", linewidth=.4)
        ax.autoscale_view()
        ax.set_aspect("equal")
        ax.set_title(case.title(), loc="left")
        ax.set_xlabel("Easting (km)")
    axes[0].set_ylabel("Northing (km)")
    handles = [Patch(facecolor=cmap(i), label=label) for i, label in
               enumerate(("Ungraded", "Grade 1", "Grade 2", "Grade 3", "Grade 4"))]
    handles.append(plt.Line2D([], [], marker="o", linestyle="", color="#b27d11", label="Top-ten priority"))
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False)
    fig.suptitle("A4 | Scenario-specific severity and rescue priorities in Hengzhou", x=.10, ha="left",
                 fontsize=14, fontweight="bold")
    fig.subplots_adjust(top=.88, bottom=.19, wspace=.22)
    fig.savefig(OUT / "a4_scenario_grids.png", dpi=200)
    plt.close(fig)


def handoff():
    fig, ax = plt.subplots(figsize=(8.0, 6.05))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    dark = "#183544"
    blue = "#24647c"
    teal = "#196953"
    purple = "#6a4977"

    def card(x, top, width, height, title, steps, product, accent, inset=False):
        bottom = top - height
        header = .043 if inset else .051
        ax.add_patch(Rectangle((x, bottom), width, height, fc="white", ec=accent, lw=1.1))
        ax.add_patch(Rectangle((x, top - header), width, header, fc=accent, ec="none"))
        ax.text(x+.016, top-header/2, title, color="white", fontsize=11.8 if inset else 12.7,
                va="center", fontweight="bold")
        for index, step in enumerate(steps):
            step_y = top - header - .029 - index*.035
            ax.plot(x+.017, step_y, "o", c=accent, markersize=3.1)
            ax.text(x+.032, step_y, step, fontsize=11.5, color=dark, va="center")
        ax.add_patch(Rectangle((x+.002, bottom+.002), width-.004, .040, fc="#eef4f6", ec="none"))
        ax.text(x+.016, bottom+.022, product, fontsize=11.3, color=accent,
                fontweight="bold", va="center")

    card(.026, .98, .443, .224, "A1  Flood mapping benchmark", (
        "Official optical, SAR and labels",
        "Align tiles; split 614 / 136 / 164",
        "Lee threshold vs. RGB + SAR RF",
    ), "Held-out area and pixel metrics", blue)
    card(.531, .98, .443, .224, "A2  Multisource fusion", (
        "RGB, SAR and pre-event water",
        "Attachment vs. GEOID pretraining",
        "Land cover and four intensity classes",
    ), "Frozen P1  ·  cutoff 0.941654", blue)

    ax.add_patch(Rectangle((.026, .379), .948, .323, fc="#f7f9fa", ec="#b6c5cb", lw=1.1))
    ax.text(.045, .676, "A3  Hengzhou event mapping", fontsize=13.8,
            color=dark, fontweight="bold", va="center")
    card(.044, .644, .425, .241, "Radar water balance", (
        "4 July Sentinel-1D: earlier water",
        "7 July GF3B + AIRSAT-05",
        "New and receded water, 52.4302 km²",
    ), "Strict / central / broad masks", teal, inset=True)
    card(.531, .644, .425, .241, "P1 transfer check", (
        "Sentinel-2 + each 7 July SAR scene",
        "Common support: 45.6212 km²",
        "Screen against pre-event water",
    ), "P1 agreement for exposure", purple, inset=True)

    card(.026, .316, .443, .224, "A4  Exposure and rescue priority", (
        "1 km grids and valid-area masks",
        "Estimate population and road exposure",
        "Score severity and rank rescue needs",
    ), "Demand and priority by scenario", teal)
    card(.531, .316, .443, .224, "A5  Emergency supply allocation", (
        "Apply road and travel-time rules",
        "Allocate 500 rations by scenario",
        "Compare detours, staging and fallback",
    ), "Delivery, gap and priority coverage", teal)

    def arrow(points, color, dashed=False):
        linestyle = "--" if dashed else "-"
        if len(points) > 2:
            xs, ys = zip(*points[:-1])
            ax.plot(xs, ys, color=color, lw=1.6, ls=linestyle, solid_capstyle="round")
        ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>",
                                     mutation_scale=13, lw=1.6, linestyle=linestyle,
                                     color=color, shrinkA=0, shrinkB=0))

    arrow([(.475,.871),(.525,.871)], blue)
    arrow([(.752,.751),(.752,.650)], blue)
    arrow([(.25,.397),(.25,.323)], teal)
    arrow([(.69,.397),(.69,.350),(.44,.350),(.44,.323)], purple, dashed=True)
    arrow([(.475,.203),(.525,.203)], teal)
    ax.plot([.035,.071], [.041,.041], color=teal, lw=1.6)
    ax.text(.082, .041, "Main workflow", fontsize=11.7, color=dark, va="center")
    ax.plot([.418,.454], [.041,.041], color=purple, lw=1.6, ls="--")
    ax.text(.466, .041, "P1 exposure check", fontsize=11.7, color=dark, va="center")
    fig.savefig(OUT / "a1_to_a5_handoff.png", dpi=240, facecolor="white")
    plt.close(fig)


def transfer_map():
    path = ROOT / "runs/a3_hengzhou_water_balance_v1/p1_crosscheck_masks.tif"
    with rasterio.open(path) as source:
        assert source.crs.to_epsg() == 32649
        bands = dict(zip(source.descriptions, source.read(), strict=True))
        b = source.bounds
        extent = (b.left/1000, b.right/1000, b.bottom/1000, b.top/1000)
    valid = bands["valid"] == 1
    gf = bands["gf3b_p1_excluding_july4_water"] == 1
    air = bands["airsat_p1_excluding_july4_water"] == 1
    assert np.array_equal((gf & air) & valid, (bands["both_p1_excluding_july4_water"] == 1) & valid)
    values = np.where(valid, 1+gf.astype(int)+2*air.astype(int), 0)
    colors = ("#b2bbc2", "#fafafa", "#347d9b", "#e5ab47", "#5c315f")
    labels = ("Unknown", "Neither P1 mask", "GF3B only", "AIRSAT-05 only", "Both P1 masks")
    fig, ax = plt.subplots(figsize=(6.6, 6.0), layout="constrained")
    ax.imshow(values, cmap=ListedColormap(colors), vmin=-.5, vmax=4.5,
              extent=extent, interpolation="nearest")
    ax.set(title="A3 | P1 transfer after excluding July 4 estimated water",
           xlabel="UTM 49N easting (km)", ylabel="UTM 49N northing (km)")
    fig.legend(handles=[Patch(facecolor=c, edgecolor="#a8b1b6", label=l) for c,l in zip(colors,labels)],
               loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(OUT / "a3_p1_transfer.png", dpi=200)
    plt.close(fig)


def submission_comparisons():
    audit = json.loads((ROOT/"paper/numeric_audit.json").read_text(encoding="utf-8"))
    summary = json.loads((ROOT/"runs/a3_hengzhou_water_balance_v1/p1_crosscheck.json").read_text(encoding="utf-8"))
    settings = ("p1_quantiles_0.30", "p1_quantiles_0.50", "p1_log_linear_0.30", "p1_log_linear_0.50")
    points = np.arange(len(settings))
    fig, ax = plt.subplots(figsize=(8.6, 3.8), layout="constrained")
    for i, (key, label, color) in enumerate((
        ("gf3b_p1_new_km2", "GF3B", "#347d9b"),
        ("airsat_p1_new_km2", "AIRSAT-05", "#e2a63b"),
        ("p1_intersection_km2", "Shared detections", "#724f79"),
    )):
        ax.bar(points + (i-1)*.23, [summary[s][key] for s in settings], .23, label=label, color=color)
    ax.set(xticks=points, xticklabels=["Quantile\n0.30", "Quantile\n0.50", "Log-linear\n0.30", "Log-linear\n0.50"],
           ylabel="Mapped positive area (km²)", xlabel="SAR mapping and reflectance white point",
           title="Frozen P1 | Comparison on the same 45.6212 km² footprint")
    ax.legend(loc="upper right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT/"a3_p1_sensitivity.png", dpi=200)
    plt.close(fig)

    chain = audit["scenario_chain"]
    orders = ("strict", "central", "broad")
    x = np.arange(3)
    fig, axes = plt.subplots(1, 3, figsize=(11.7, 3.7), layout="constrained")
    for ax, key, color, title, unit in (
        (axes[0], "new_km2", "#387e94", "A3 | New inundation", "Area (km²)"),
        (axes[1], "demand", "#387e94", "A4 | Supported demand", "Ration equivalents"),
    ):
        bars = ax.bar(x, [chain[c][key] for c in orders], color=color, width=.55)
        ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.margins(y=.21)
        ax.set(title=title, ylabel=unit)
    ax = axes[2]
    delivered = [chain[c]["delivered"] for c in orders]
    gap = [chain[c]["gap"] for c in orders]
    ax.bar(x, delivered, color="#387e94", width=.55, label="Delivered")
    bars = ax.bar(x, gap, bottom=delivered, color="#dcaa57", width=.55, label="Shortfall")
    ax.bar_label(bars, labels=[f"{100*chain[c]['coverage']:.1f}% served" for c in orders], padding=3, fontsize=8)
    ax.set(title="A5 | Original entrance policy", ylabel="Ration equivalents")
    ax.margins(y=.22)
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    for ax in axes:
        ax.set(xticks=x, xticklabels=[c.title() for c in orders])
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT/"a3_to_a5_results.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    team_archive = ROOT / "Q1_LaTeX.zip"
    if team_archive.is_file():
        with zipfile.ZipFile(team_archive) as archive:
            (OUT / "q1_three_panel.png").write_bytes(archive.read("figs/q1_three_panel.png"))
    grid_map()
    handoff()
    transfer_map()
    submission_comparisons()
