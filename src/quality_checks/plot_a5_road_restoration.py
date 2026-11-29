"""Render the tested restoration corridors and priority coverage gains."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np
from pyproj import Transformer


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT/"runs/a5_road_restoration_v1"
PLANS = ("closed","x474","x474_plus_1","x474_plus_3","x474_plus_6_3")
LABELS = ("Closed","X474 only","X474 + rank 1","X474 + rank 3","X474 + ranks 6, 3")


def main():
    graph = json.loads((ROOT/"runs/a4_a5_hengzhou_scenarios_v1/osm_buffered_graph.json").read_bytes())
    restored = json.loads((RUN/"segments.geojson").read_bytes())["features"]
    hubs = json.loads((ROOT/"runs/a5_expanded_backup_hubs_v1/report.json").read_bytes())["sites"]
    project = Transformer.from_crs(4326,32649,always_xy=True)

    def xy(coords):
        return np.column_stack(project.transform(*np.array(coords).T))/1000

    with (RUN/"scenario_results.csv").open(newline="",encoding="utf8") as f:
        results = {(r["plan"],r["AB_state"],r["scenario"]):r for r in csv.DictReader(f)}
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10.25,3.65),layout="constrained")
    road_lines = [xy([graph["nodes"][str(r["a"])],graph["nodes"][str(r["b"])]]) for r in graph["roads"]]
    ax.add_collection(LineCollection(road_lines,colors="#bbc4c1",linewidths=.55))
    x474 = next(f for f in restored if f["properties"]["plan"]=="x474")
    main = x474["geometry"]["coordinates"]
    colors = ("#a4482c","#24735a")
    for f in restored:
        if f["properties"]["plan"]=="x474_plus_6_3":
            coords = f["geometry"]["coordinates"]
            ax.plot(*xy(coords).T,color=colors[coords!=main],lw=2.7,zorder=3)
    for r in hubs:
        if r["site"] not in ("backup_a","backup_b"):
            continue
        label = r["site"][-1].upper()
        spot = xy([[r["lon"],r["lat"]]])[0]
        ax.scatter(*spot,marker="X" if label=="A" else "^",c="#334661",s=55,zorder=5)
        ax.annotate(label,spot,xytext=(4,4),textcoords="offset points",weight="bold")
    ax.set(xlim=(326.4,334.8),ylim=(2530.9,2535.1),aspect="equal",
           xlabel="UTM 49N easting (km)",ylabel="Northing (km)",title="A | Conditional segment locations")
    ax.legend(handles=[Line2D([],[],color=colors[0],lw=2,label="X474 test segment"),
                       Line2D([],[],color=colors[1],lw=2,label="Six additional segments")],
              loc="lower left",frameon=False,fontsize=8)
    ypos=np.arange(len(PLANS))
    for suffix,offset,color in (("strict",-.22,"#2a627e"),("central",0,"#409584"),("broad",.22,"#aaa163")):
        rows=[results[plan,"A_cut",suffix] for plan in PLANS]
        bx.barh(ypos+offset,[100*float(r["top10_coverage"]) for r in rows],height=.19,label=suffix.title(),color=color)
    bx.set(yticks=ypos,yticklabels=LABELS,xlabel="Top-ten ration coverage (%)",title="B | A cut, 250 rations releasable")
    bx.invert_yaxis()
    bx.legend(loc="upper right",frameon=False,fontsize=8)
    bx.grid(axis="x",alpha=.2)
    for a in (ax,bx):
        a.tick_params(labelsize=8)
        a.spines[["top","right"]].set_visible(False)
    fig.savefig(ROOT/"paper/figures/a5_road_restoration.png",dpi=250,facecolor="white")
    print("Road restoration figure written.")


if __name__=="__main__":
    main()
