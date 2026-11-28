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
    fig, ax = plt.subplots(figsize=(8.3, 2.45))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    blue, teal, purple = "#225e78", "#196953", "#684778"

    def card(x, y, title, detail, accent):
        ax.add_patch(Rectangle((x, y), .293, .33, fc="#f6f9fa", ec=accent, lw=1))
        ax.plot([x, x + .293], [y + .33, y + .33], color=accent, lw=2)
        ax.text(x + .014, y + .23, title, fontsize=12, color=accent, fontweight="bold")
        ax.text(x + .014, y + .048, detail, fontsize=10.2, color="#23353d",
                va="bottom", linespacing=1.35)

    def arrow(start, end, color, dashed=False):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=11,
                                     lw=1.25, ls="--" if dashed else "-", color=color,
                                     shrinkA=0, shrinkB=0))

    x0, x1, x2 = .009, .3535, .698
    top, bottom = .62, .07
    card(x0, top, "A1  Attachment benchmark", "Lee threshold and RGB + SAR RF\nSpatial holdout and area error", blue)
    card(x1, top, "A2  Fusion and grading", "Optical water evidence and SAR\nFrozen P1 checkpoint", blue)
    card(x2, top, "A3  Hengzhou transfer", "P1 on two event SAR scenes\nAgreement on common support", purple)
    card(x0, bottom, "A3  Radar consensus", "Earlier and event water\nThree new-inundation masks", teal)
    card(x1, bottom, "A4  Exposure and priority", "Grid, population and roads\nDemand and priority per scenario", teal)
    card(x2, bottom, "A5  Supply allocation", "Accessible routes and inventory\nCoverage and unmet demand", teal)
    for y, color in ((top + .165, blue), (bottom + .165, teal)):
        for a, b in ((x0, x1), (x1, x2)):
            arrow((a + .297, y), (b - .006, y), color)
    ax.plot([x2 + .148, x2 + .148, x1 + .148], [top, .51, .51],
            ls="--", color=purple, lw=1.25)
    arrow((x1 + .148, .51), (x1 + .148, bottom + .337), purple, dashed=True)
    ax.text(.57, .55, "Exposure cross-check", fontsize=9, color=purple)
    fig.savefig(OUT / "a1_to_a5_handoff.png", dpi=300, facecolor="white")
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
