"""Reconcile backup-hub dispatch and draw shared-scale stress route maps."""
import csv
from collections import defaultdict
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
from pyproj import Transformer
import rasterio
from rasterio.plot import plotting_extent


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/a5_expanded_backup_hubs_v1"
CASES = ("strict", "central", "broad")
COLORS = {"backup_a": "#98401f", "backup_b": "#23663c"}


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def run():
    report = json.loads((RUN / "report.json").read_bytes())
    routes = json.loads((RUN / "routes.geojson").read_bytes())["features"]
    route_rows = read(RUN / "route_audit.csv")
    totals = defaultdict(float)
    src_totals = defaultdict(float)
    caps = {row["plan"]: row for row in report["worst"]}
    for row in route_rows:
        key = row["plan"], row["scenario"], row["unit_id"]
        totals[key] += float(row["rations"])
        src_totals[key[:2] + (row["site"],)] += float(row["rations"])
        assert row["site"] in COLORS and float(row["minutes"]) <= 45 and float(row["connector_m"]) <= 800
    for (plan, _, site), rations in src_totals.items():
        assert rations <= caps[plan][site] + 1e-5
    grouped = defaultdict(lambda: np.zeros(4))
    for row in read(RUN / "dispatch_by_grid.csv"):
        key = row["plan"], row["scenario"], row["unit_id"]
        d, y = float(row["supported_demand"]), float(row["delivered"])
        is_top = row["a4_top10"] == "True"
        np.testing.assert_allclose(totals[key], y, rtol=0, atol=1e-5)
        grouped[key[:2]] += (d, y, d * is_top, y * is_top)
    for row in report["scenarios"]:
        d, y, dt, yt = grouped[row["plan"], row["scenario"]]
        np.testing.assert_allclose([d, y, d-y, yt/dt], [row[k] for k in
                                   ("demand", "delivered", "gap", "top10_coverage")], atol=1e-5, rtol=0)

    project = Transformer.from_crs(4326, 32649, always_xy=True)

    def project_line(coords):
        return np.column_stack(project.transform(*np.array(coords).T)) / 1000

    site_xy = {s["site"]: project_line([[s["lon"], s["lat"]]])[0] for s in report["sites"]}
    a4 = ROOT / "runs/a4_a5_hengzhou_expanded_v1/a4_grids_1000m.csv"
    rank_rows = read(a4)
    road_path = ROOT / "runs/a4_a5_hengzhou_scenarios_v1/osm_buffered_graph.json"
    graph = json.loads(road_path.read_bytes())
    road_lines = [project_line([graph["nodes"][str(r["a"])], graph["nodes"][str(r["b"])]])
                  for r in graph["roads"]]
    map_points = np.vstack([project_line(f["geometry"]["coordinates"]) for f in routes] +
                           [site_xy["southeast_ingress"], site_xy["eastern_temporary"]])
    low, high = map_points.min(axis=0)-1.5, map_points.max(axis=0)+1.5
    for plan, filename in (("backup", "a5_backup_hub_routes.png"),
                           ("hybrid", "a5_backup_hybrid_routes.png")):
        mapped = [f for f in routes if f["properties"]["plan"] == plan]
        fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.25), sharex=True, sharey=True)
        fig.subplots_adjust(left=.066, right=.988, top=.91, bottom=.19, wspace=.09)
        raster = ROOT / "runs/a3_hengzhou_expanded_v1/expanded_masks.tif"
        with rasterio.open(raster) as ds:
            extent = tuple(x / 1000 for x in plotting_extent(ds))
            domain = ds.read(ds.descriptions.index("domain") + 1) == 1
            for ax, case in zip(axes, CASES):
                wet = ds.read(ds.descriptions.index(case + "_new") + 1)
                view = np.where(domain, np.where(wet == 255, 2, wet == 1), 0)
                ax.imshow(view, extent=extent, cmap=ListedColormap(["#f9faf8", "#79c4e5", "#dfdedb"]),
                          interpolation="nearest", vmin=0, vmax=2, zorder=0)
                ax.add_collection(LineCollection(road_lines, color="#a7aca8", linewidth=.36, alpha=.58, zorder=1))
                grid = {r["unit_id"]: int(r["priority_rank"]) for r in rank_rows
                        if r["scenario"] == case and r["priority_rank"] and int(r["priority_rank"]) <= 10}
                served = {f["properties"]["unit_id"] for f in mapped if f["properties"]["scenario"] == case
                          and f["properties"]["top10"]}
                for unit, rank in grid.items():
                    x, y = map(int, unit.split("_")[-2:])
                    ax.add_patch(Rectangle((x, y), 1, 1, fill=False, ec="#432f5f",
                                           lw=1.25 if unit in served else .55, zorder=2))
                    if unit in served:
                        ax.text(x + .14, y + .86, str(rank), ha="left", va="top", color="#432f5f",
                                fontsize=8, fontweight="bold",
                                bbox=dict(boxstyle="square,pad=.12", fc="white", ec="none"), zorder=8)
                for f in mapped:
                    p = f["properties"]
                    if p["scenario"] != case:
                        continue
                    line = project_line(f["geometry"]["coordinates"])
                    ax.plot(*line.T, color=COLORS[p["site"]], lw=1.95 if p["top10"] else .9,
                            ls="-" if p["kind"] == "road" else "--", alpha=.98 if p["top10"] else .62, zorder=3)
                for site, label in (("backup_a", "A"), ("backup_b", "B"),
                                    ("southeast_ingress", "SE"), ("eastern_temporary", "E")):
                    x, y = site_xy[site]
                    active = site in COLORS
                    color = COLORS.get(site, "#902d3b")
                    ax.scatter([x], [y], marker="^" if active else "X", s=35, color=color,
                               edgecolor="white", linewidth=.5, zorder=6)
                    ax.annotate(label, (x, y), xytext=(5, -2), textcoords="offset points",
                                fontsize=8, weight="bold", color=color, zorder=7)
                ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), aspect="equal")
                ax.set_title(case.capitalize(), fontsize=12, fontweight="bold", loc="left")
                ax.tick_params(axis="both", labelsize=7, length=2)
                for spine in ax.spines.values():
                    spine.set_color("#c0c8c4")
            axes[0].set_ylabel("UTM 49N northing (km)", fontsize=8)
            axes[1].set_xlabel("UTM 49N easting (km)", fontsize=8)
        legend = [Patch(facecolor="#79c4e5", label="New inundation"),
                  Patch(facecolor="#dfdedb", label="Unknown"),
                  Patch(fill=False, edgecolor="#432f5f", label="Top-ten grid (rank if served)"),
                  Line2D([], [], color=COLORS["backup_a"], label="Hub A route"),
                  Line2D([], [], color=COLORS["backup_b"], label="Hub B route"),
                  Line2D([], [], color="#4a4949", ls="--", label="Modeled connector"),
                  Line2D([], [], color="#902d3b", ls="none", marker="X", label="Failed site")]
        fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False, fontsize=8, columnspacing=1.35)
        fig.savefig(ROOT / "paper/figures" / filename, dpi=270, facecolor="white")
        plt.close(fig)
    print(f"Verified {len(route_rows)} source-to-grid shipments and all nine allocation summaries.")


if __name__ == "__main__":
    run()
