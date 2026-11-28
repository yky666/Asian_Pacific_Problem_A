"""Verify plan recourse from archived OD costs, then render figures and tables."""

import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import rasterio

from plot_flood_rescue_overlay import project

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT/"runs/a5_expanded_plans_v1"
sys.path.insert(0, str(ROOT/"src/data"))
from optimize_a5_robust_stock import CASES, optimize


def audit(report):
    cfg = json.loads((ROOT/"configs/data/a5_hengzhou_planning_scenarios.json").read_bytes())
    with (RUN/"od_costs.csv").open(newline="",encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    with (RUN/"dispatch_by_grid.csv").open(newline="",encoding="utf-8") as stream:
        deliveries = list(csv.DictReader(stream))
    for archived in report["plans"]:
        weights = archived["stock"]
        data, costs = {}, {}
        for case in CASES:
            scoped = [row for row in rows if row["network"] == archived["network"] and row["scenario"] == case]
            data[case] = {"units":scoped,"demand":np.array([float(r["supported_demand"]) for r in scoped]),
                          "top":np.array([r["a4_top10"]=="True" for r in scoped])}
            costs[case] = np.array([[float(r[site]) if r[site] else np.inf for r in scoped] for site in weights])
        replay, _ = optimize(data,costs,np.array(list(weights.values())),dict.fromkeys(CASES,0),cfg)
        assert sum(weights.values())==500
        for case in CASES:
            expected = archived["scenarios"][case]
            saved = [r for r in deliveries if (r["network"],r["plan"],r["scenario"]) ==
                                              (archived["network"],archived["plan"],case)]
            np.testing.assert_allclose(sum(float(r["delivered"]) for r in saved),expected["delivered"],atol=2e-6)
            for field in ("demand","delivered","coverage","top10_coverage","gap","unreachable"):
                np.testing.assert_allclose(replay["scenarios"][case][field],expected[field],atol=2e-6)
    print(f"Verified six plan/network combinations and {len(deliveries)} dispatch records.")


def render(report):
    map_dir = ROOT/"runs/a3_hengzhou_expanded_v1"
    graph = json.loads((ROOT/"runs/a4_a5_hengzhou_scenarios_v1/osm_buffered_graph.json").read_bytes())
    xy = dict(zip(graph["nodes"],project(graph["nodes"].values()),strict=True))
    roads = np.array([[xy[str(r["a"])],xy[str(r["b"])]] for r in graph["roads"]])
    diagnostic = report["west_broad"]
    repair = diagnostic["minimal_repair_example"]["segments"]
    west,east = project([diagnostic["west_lonlat"],report["eastern_site"]["lonlat"]])
    with rasterio.open(map_dir/"expanded_masks.tif") as ds:
        wet = ds.read(ds.descriptions.index("broad_new")+1)
        frame = ds.read(ds.descriptions.index("domain")+1)==1
        image = np.where(frame,np.where(wet==255,1,np.where(wet==1,2,0)),0)
        l,b,r,t = ds.bounds
    fig,(whole,detail) = plt.subplots(1,2,figsize=(7.9,3.60),width_ratios=[1.22,1])
    extent = (l/1000,r/1000,b/1000,t/1000)
    clips = [extent,(west[0]-.56,west[0]+.44,west[1]-.52,west[1]+.14)]
    palette = ListedColormap(["#ffffff","#e0e3e6","#71a7b7"])
    for ax,clip,title in zip((whole,detail),clips,("A  |  Stock locations","B  |  West entrance detail"),strict=True):
        ax.imshow(image,extent=extent,cmap=palette,vmin=0,vmax=2,interpolation="nearest")
        ax.add_collection(LineCollection(roads,color="#a1a8ac",lw=.52,zorder=2))
        ax.set(xlim=clip[:2],ylim=clip[2:])
        ax.set_title(title,loc="left",fontsize=11,fontweight="bold")
        ax.set_xlabel("UTM 49N easting (km)",fontsize=9)
        ax.tick_params(labelsize=7)
        ax.spines[["top","right"]].set_visible(False)
        ax.scatter(*west,s=37,facecolor="#56396f",edgecolor="white",zorder=5)
    whole.set_ylabel("UTM 49N northing (km)",fontsize=9)
    whole.scatter(*east,s=43,marker="^",facecolor="#16664d",edgecolor="white",zorder=5)
    whole.annotate("East candidate",east,xytext=(-9,8),textcoords="offset points",ha="right",fontsize=8,color="#164a44")
    whole.annotate("West entrance",west,xytext=(4,8),textcoords="offset points",fontsize=8,color="#402953")
    detail.add_collection(LineCollection([project(e["coordinates"]) for e in repair],color="#b84925",lw=3,zorder=4))
    for i,e in enumerate(repair,1):
        x,y=project(e["coordinates"]).mean(axis=0)
        detail.annotate(str(i),(x,y),xytext=(8,0),textcoords="offset points",fontsize=9,color="#903d26",
                        bbox={"facecolor":"white","edgecolor":"none","alpha":.82,"pad":.5})
    left,right,bottom,top = clips[1]
    whole.add_patch(Rectangle((left,bottom),right-left,top-bottom,fill=False,ec="#56396f",lw=.8))
    fig.legend(handles=[
        Line2D([],[],color="#b84925",lw=3,label="Closure segments on diagnostic path"),
        Rectangle((0,0),1,1,fc="#71a7b7",label="Broad new inundation"),
        Rectangle((0,0),1,1,fc="#e0e3e6",label="Unknown"),
        Line2D([],[],color="#a1a8ac",lw=1,label="OSM roads")
    ],loc="lower center",ncol=2,frameon=False,fontsize=8)
    fig.subplots_adjust(left=.10,right=.98,bottom=.23,top=.90,wspace=.28)
    fig.savefig(ROOT/"paper/figures/a5_expanded_west_cut.png",dpi=320,facecolor="white")


def write_table(report):
    labels = {"current":"Current entrances","origins_rebalanced":"Rebalanced entrances",
              "east_preposition":"Eastern preposition"}
    rows = []
    for plan in report["plans"]:
        pressure = plan["network"]=="unknown_closed"
        name = "" if pressure else labels[plan["plan"]]
        graph = "Unknown closed" if pressure else "Wet closure"
        rate = lambda value: f"{value*100:.2f}\\%"
        cells = [f'{rate(v["coverage"])} / {rate(v["top10_coverage"])}' for v in plan["scenarios"].values()]
        rows.append(" & ".join([name,graph,*cells,f'{plan["worst_gap_rations"]:,.2f}'])+" \\\\")
    (ROOT/"paper/expanded_plan_rows.tex").write_text("\n".join(rows)+"\n",encoding="utf-8")


if __name__ == "__main__":
    report = json.loads((RUN/"report.json").read_bytes())
    audit(report)
    render(report)
    write_table(report)
