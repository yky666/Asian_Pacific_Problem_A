"""Combine A3 masks, A4 priority grids and archived OSM road intersections."""

import csv
import json
from pathlib import Path

from matplotlib import patheffects
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MultipleLocator
import numpy as np
import rasterio
from rasterio.warp import transform


ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
CASES = ("strict", "central", "broad")
COLORS = ("#e5e8eb", "#ffffff", "#186fa0")
EDGE = "#493c7d"
ROAD = "#818e9d"
WET_ROAD = "#bd430a"
DETAILS = (
    ("D", "central", "Priority grid", (323.6, 325.4, 2532.6, 2534.4), (324, 2533), None),
    ("E", "broad", "X579", (320.6, 322.4, 2535.35, 2537.15), (321, 2536), "X579"),
    ("F", "broad", "X474", (319.25, 321.05, 2531.5, 2533.3), (320, 2532), "X474"),
)


def project(points):
    x, y = zip(*points)
    return np.column_stack(transform("EPSG:4326", "EPSG:32649", x, y)) / 1000


def context_roads(extent):
    graph = json.loads((RUNS/"a4_a5_hengzhou_scenarios_v1/osm_buffered_graph.json").read_bytes())
    xy = dict(zip(graph["nodes"], project(graph["nodes"].values()), strict=True))
    segments = np.asarray([[xy[str(edge["a"])], xy[str(edge["b"])]] for edge in graph["roads"]])
    lo = np.asarray([extent[0], extent[2]])
    hi = np.asarray([extent[1], extent[3]])
    visible = np.all((segments.max(axis=1) >= lo) & (segments.min(axis=1) <= hi), axis=1)
    return segments[visible], {edge["way"]: edge["ref"] for edge in graph["roads"]}


def exposed_roads(case, road_refs):
    folder = RUNS/f"a4_s1d_{case}_consensus_exposure_v1"
    features = json.loads((folder/"road_intersections.geojson").read_bytes())["features"]
    report = json.loads((folder/"summary.json").read_bytes())
    segments = []
    named = {}
    for feature in features:
        geom = feature["geometry"]
        if geom["type"] == "LineString":
            lines = [project(geom["coordinates"])]
        elif geom["type"] == "MultiLineString":
            lines = [project(line) for line in geom["coordinates"]]
        else:
            raise ValueError(f"Unexpected geometry: {geom['type']}")
        segments.extend(lines)
        ref = road_refs.get(feature["properties"]["osm_id"])
        if ref in ("X579", "X474"):
            named.setdefault(ref, []).extend(lines)
    length = sum(np.linalg.norm(np.diff(line, axis=0), axis=1).sum() for line in segments)
    archived = report["roads_potentially_exposed_m"] / 1000
    if not np.isclose(length, archived, atol=1e-5, rtol=0):
        raise ValueError(f"{case}: rendered road length {length}, expected {archived}")
    return segments, named, report, length


def overlay():
    with (RUNS/"a4_a5_hengzhou_scenarios_v1/a4_grids_1000m.csv").open(
            newline="", encoding="utf-8-sig") as stream:
        records = list(csv.DictReader(stream))
    fig, axes = plt.subplots(1, 3, figsize=(11.3, 6.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=.08, right=.985, top=.82, bottom=.20, wspace=.17)
    fig.text(.08, .95, "Flood exposure and rescue priorities in the Liulan study area",
             fontsize=18, weight="bold", color="#1c3243")
    fig.text(.08, .90, "7 July 2026 · Same mapped extent and 1 km assessment grid in each panel",
             fontsize=11, color="#465966")
    with rasterio.open(RUNS/"a3_hengzhou_water_balance_v1/water_balance_masks.tif") as ds:
        assert ds.crs.to_epsg() == 32649
        b = ds.bounds
        extent = (b.left/1000, b.right/1000, b.bottom/1000, b.top/1000)
        view = (317., 326., 2531., 2544.)
        network, refs = context_roads(view)
        for letter, case, ax in zip("ABC", CASES, axes, strict=True):
            selected = [r for r in records if r["scenario"] == case]
            relevant = sorted((r for r in selected if r["priority_rank"] and int(r["priority_rank"]) <= 10),
                              key=lambda r: int(r["priority_rank"]))
            assert len(selected) == 117 and len(relevant) == 10
            case_roads, named_roads, report, length = exposed_roads(case, refs)
            prefix = case+"_consensus_"
            assert report["valid_band"] == prefix+"valid" and report["flood_band"] == prefix+"new"
            valid, wet = [ds.read(ds.descriptions.index(prefix+part)+1) == 1 for part in ("valid", "new")]
            assert not np.any(wet & ~valid)
            assert np.isclose(wet.sum()*abs(ds.transform.a*ds.transform.e)/1e6, report["flood_area_km2"])
            values = np.where(valid, np.where(wet, 2, 1), 0)
            ax.imshow(values, extent=extent, interpolation="nearest", cmap=ListedColormap(COLORS),
                      vmin=-.5, vmax=2.5, zorder=1)
            grid = []
            marked = []
            for row in selected:
                e, n = map(int, row["unit_id"].rsplit("_", 2)[1:])
                grid.append(Rectangle((e, n), 1, 1))
            ax.add_collection(PatchCollection(grid, facecolor="none", edgecolor="#7c8b97",
                                              linewidth=.32, alpha=.48, zorder=2))
            ax.add_collection(LineCollection(network, colors=ROAD, linewidth=.45, alpha=.8, zorder=3))
            ax.add_collection(LineCollection(case_roads, colors=WET_ROAD, linewidths=1.55, capstyle="round",
                path_effects=[patheffects.Stroke(linewidth=2.45, foreground="#fff4dd"), patheffects.Normal()],
                zorder=5))
            for row in relevant:
                e, n = map(int, row["unit_id"].rsplit("_", 2)[1:])
                marked.append(Rectangle((e+.028, n+.028), .944, .944))
                rank = int(row["priority_rank"])
                ax.text(e+.17, n+.79, str(rank), ha="center", va="center", color="white",
                        weight="bold", fontsize=10.5, zorder=7,
                        bbox=dict(boxstyle="round,pad=.19", facecolor=EDGE, edgecolor="white", linewidth=.55))
            ax.add_collection(PatchCollection(marked, facecolor="none", edgecolor=EDGE, linewidth=1.15, zorder=6))
            for ref, lines in named_roads.items():
                lengths = [np.linalg.norm(np.diff(line, axis=0), axis=1).sum() for line in lines]
                if sum(lengths) < .10:
                    continue
                line = lines[int(np.argmax(lengths))]
                ax.annotate(ref, line[len(line)//2], xytext=(8, -14 if ref == "X579" else 12),
                            textcoords="offset points", color="#74300d", fontsize=10.0, weight="bold",
                            bbox=dict(fc="white", ec="none", alpha=.92, pad=.65),
                            arrowprops=dict(arrowstyle="-", color="#74300d", lw=.7), zorder=8)
            for key, zoom_case, _, (x0, x1, y0, y1), *_ in DETAILS:
                if zoom_case != case:
                    continue
                ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False,
                                       ec="#263743", lw=1.2, ls=(0, (3, 2)), zorder=9))
                ax.text(x0+.04, y1+.09, key, fontsize=10, color="#263743", weight="bold",
                        ha="left", va="bottom", bbox=dict(fc="white", ec="none", pad=1), zorder=10)
            ax.set(xlim=view[:2], ylim=view[2:], aspect="equal")
            ax.xaxis.set_major_locator(MultipleLocator(2))
            ax.yaxis.set_major_locator(MultipleLocator(2))
            ax.tick_params(labelsize=10.5, length=3, color="#62737d")
            for spine in ax.spines.values():
                spine.set_color("#8a9ba5")
            ax.set_title(f"{letter}   {case.capitalize()} scenario", loc="left", pad=23,
                         fontsize=12, fontweight="bold", color="#223c4c")
            ax.text(0, 1.022, f"New {report['flood_area_km2']:.2f} km²  ·  Road {length:.2f} km",
                    transform=ax.transAxes, fontsize=10.2, color="#344c5d")
    axes[0].set_ylabel("Northing (km)")
    fig.supxlabel("UTM Zone 49N easting (km)", fontsize=10, y=.127)
    legend = [Patch(fc=COLORS[2], label="New inundation"),
              Patch(fc=COLORS[0], label="Unobserved within raster"),
              Line2D([], [], color=ROAD, linewidth=1.0, label="OSM road"),
              Line2D([], [], color=WET_ROAD, linewidth=2, label="Road intersecting new inundation"),
              Patch(fc="white", ec=EDGE, linewidth=1.4, label="Rescue rank (1–10)"),
              Line2D([], [], color="#263743", lw=1.2, ls="--", label="Detail windows D–F")]
    fig.legend(handles=legend, loc="lower left", bbox_to_anchor=(.07,.048),
               frameon=False, ncol=3, fontsize=10.5, columnspacing=1.55)
    fig.text(.08,.023,"Road overlap indicates potential exposure. Field access requires verification.",
             color="#475968", fontsize=8.5)
    out = ROOT / "paper/figures/a3_a4_rescue_overlay.png"
    fig.savefig(out, dpi=310)
    plt.close(fig)
    print("Rendered all 30 priority ranks, and verified road geometry lengths against the three A4 summaries.")


def detail():
    with (RUNS/"a4_a5_hengzhou_scenarios_v1/a4_grids_1000m.csv").open(
            newline="", encoding="utf-8-sig") as stream:
        records = {(r["scenario"], r["unit_id"]): r for r in csv.DictReader(stream)}
    fig, axes = plt.subplots(1, 3, figsize=(7.7, 3.48))
    fig.subplots_adjust(left=.083, right=.993, bottom=.31, top=.79, wspace=.19)
    with rasterio.open(RUNS/"a3_hengzhou_water_balance_v1/water_balance_masks.tif") as ds:
        b = ds.bounds
        extent = (b.left/1000, b.right/1000, b.bottom/1000, b.top/1000)
        for ax, (letter, case, title, (x0, x1, y0, y1), (e, n), ref) in zip(axes, DETAILS, strict=True):
            network, refs = context_roads((x0, x1, y0, y1))
            roads, named, _, _ = exposed_roads(case, refs)
            grid_id = f"utm49_1000_{e}_{n}"
            grid = records[(case, grid_id)]
            assert int(grid["priority_rank"]) in (1, 5)
            valid, wet = [ds.read(ds.descriptions.index(f"{case}_consensus_{s}")+1) == 1
                          for s in ("valid", "new")]
            values = np.where(valid, np.where(wet, 2, 1), 0)
            ax.imshow(values, extent=extent, interpolation="nearest", cmap=ListedColormap(COLORS),
                      vmin=-.5, vmax=2.5, zorder=1)
            ax.add_collection(LineCollection(network, colors=ROAD, linewidth=.65, zorder=2))
            target = named[ref] if ref else roads
            ax.add_collection(LineCollection(target, colors=WET_ROAD, linewidth=2.1, zorder=4,
                path_effects=[patheffects.Stroke(linewidth=3.0, foreground="#fff4dd"), patheffects.Normal()]))
            ax.add_patch(Rectangle((e,n), 1, 1, fill=False, ec=EDGE, lw=1.6, zorder=5))
            ax.text(e+.09, n+.92, f"Rank {grid['priority_rank']}", ha="left", va="top",
                        color="white", fontsize=10.5, weight="bold", zorder=6,
                    bbox=dict(boxstyle="round,pad=.18", fc=EDGE, ec="white", lw=.6))
            ax.set(xlim=(x0,x1), ylim=(y0,y1), aspect="equal")
            ax.set_title(f"{letter}   {title}", fontsize=11.3, weight="bold", loc="left", pad=14)
            ax.text(0,1.02,f"{case.capitalize()} scenario",transform=ax.transAxes,fontsize=9,
                    color="#445766")
            ax.xaxis.set_major_locator(MultipleLocator(.5))
            ax.yaxis.set_major_locator(MultipleLocator(.5))
            ax.tick_params(labelsize=8.5, length=3, color="#697b88")
            if ax != axes[0]:
                ax.tick_params(labelleft=False)
            ax.plot((x0+.10,x0+.60),(y0+.11,y0+.11),color="#1e3344",lw=1.5,
                    path_effects=[patheffects.Stroke(linewidth=2.8, foreground="white"), patheffects.Normal()],
                    zorder=6)
            ax.text(x0+.10,y0+.15,"500 m",fontsize=8.5,color="#1e3344",zorder=6,
                    bbox=dict(fc="white",ec="none",pad=.5))
    fig.text(.083,.980,"Priority grids and road checks",fontsize=15,weight="bold",va="top",color="#1c3243")
    axes[0].set_ylabel("Northing (km)", fontsize=9.5)
    fig.supxlabel("UTM Zone 49N easting (km)",fontsize=9.5,y=.18)
    fig.legend(handles=[Patch(fc=COLORS[2],label="New inundation"),Patch(fc=COLORS[0],label="Unobserved"),
                Line2D([],[],color=ROAD,label="OSM road"),Line2D([],[],color=WET_ROAD,label="Road overlap"),
                Patch(fc="white",ec=EDGE,label="Selected 1 km grid")],
               loc="lower center",bbox_to_anchor=(.52,.047),ncol=3,frameon=False,fontsize=10.3)
    fig.savefig(ROOT/"paper/figures/a4_priority_road_details.png",dpi=360)
    plt.close(fig)


def comparison():
    with (RUNS/"a4_a5_hengzhou_scenarios_v1/a4_grids_1000m.csv").open(
            newline="", encoding="utf-8-sig") as stream:
        records = {(r["scenario"], r["unit_id"]): r for r in csv.DictReader(stream)}
    _, refs = context_roads((317,326,2531,2544))
    totals = {}
    for case in CASES:
        _, named, _, _ = exposed_roads(case, refs)
        totals[case] = {ref: sum(np.linalg.norm(np.diff(line, axis=0), axis=1).sum()
                                 for line in named.get(ref, [])) for ref in ("X579", "X474")}
    fig, (ranks, roads) = plt.subplots(1, 2, figsize=(7.7, 3.25), layout="constrained",
                                      gridspec_kw={"width_ratios":[1, .96]})
    ids = [f"utm49_1000_{e}_{n}" for *_, (e,n), ref in DETAILS]
    data = np.array([[int(records[c,i]["priority_rank"]) for c in CASES] for i in ids])
    ranks.imshow(data<=10, cmap=ListedColormap(["#f0f3f5", "#e0d8f0"]),
                 vmin=0, vmax=1, aspect="auto")
    for j,k in np.ndindex(data.shape):
        ranks.text(k,j,str(data[j,k]),ha="center",va="center",fontsize=13,
                   weight="bold" if data[j,k]<=10 else "normal",color="#2b2750")
    ranks.set(xticks=range(3),xticklabels=[c.title() for c in CASES],
              yticks=range(3),yticklabels=["D · Shared grid","E · X579 grid","F · X474 grid"],
              title="Rescue rank across scenarios")
    ranks.text(.5,-.20,"Purple cells are in the top ten",transform=ranks.transAxes,
               ha="center",fontsize=9.5,color=EDGE)
    x=np.arange(3)
    for index,(ref,color) in enumerate((("X579","#a9451b"),("X474","#d08543"))):
        bars=roads.bar(x+(index-.5)*.33,[totals[c][ref] for c in CASES],
                       width=.28,color=color,label=ref)
        roads.bar_label(bars,labels=[f"{bar.get_height():.2f}" if bar.get_height() >= .005 else "0"
                                    for bar in bars],padding=2,fontsize=8)
    roads.set(xticks=x,xticklabels=[c.title() for c in CASES],
              ylabel="Intersecting road (km)",title="Road overlap across the study area")
    roads.margins(y=.22)
    roads.legend(frameon=False,loc="upper left",ncol=2,fontsize=9)
    for ax in (ranks,roads):
        ax.spines[["right","top"]].set_visible(False)
        ax.tick_params(labelsize=9)
    fig.savefig(ROOT/"paper/figures/a4_priority_road_comparison.png",dpi=310)
    plt.close(fig)


if __name__ == "__main__":
    overlay()
    detail()
    comparison()
