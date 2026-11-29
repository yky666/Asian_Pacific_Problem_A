"""Map marginal grids and compare service by stock after either hub fails."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from pyproj import Transformer

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/"runs/a5_extra_segments_v1"

def read(name):
    with (RUN/name).open(newline="",encoding="utf8") as f:
        return list(csv.DictReader(f))

def plot():
    grids=read("new_grids.csv")
    results=read("five_seven.csv")
    by_grid={(r["AB_state"],r["scenario"],r["unit_id"]):r for r in grids}
    source=json.loads((ROOT/"runs/a5_road_restoration_v1/segments.geojson").read_bytes())["features"]
    five={tuple(map(tuple,f["geometry"]["coordinates"])) for f in source if f["properties"]["plan"]=="x474_plus_3"}
    seven={tuple(map(tuple,f["geometry"]["coordinates"])) for f in source if f["properties"]["plan"]=="x474_plus_6_3"}
    project=Transformer.from_crs(4326,32649,always_xy=True)
    fig,axes=plt.subplots(1,2,figsize=(10,4.0),layout="constrained")
    ax,bx=axes
    colors={"strict":"#52869d","central":"#cb6739","broad":"#508251"}
    drawn={}
    for (state,case,grid),r in by_grid.items():
        if state not in ("A_cut","B_cut"):
            continue
        drawn.setdefault(grid,set()).add(case)
    for grid,cases in drawn.items():
        x,y=map(int,grid.split("_")[-2:])
        color=colors["central" if "central" in cases else next(iter(sorted(cases)))]
        ax.add_patch(Rectangle((x,y),1,1,facecolor=color,edgecolor="#25364b",alpha=.34))
        ax.text(x+.5,y+.5,f"{x}/{y}",ha="center",va="center",fontsize=8)
        ax.update_datalim([(x,y),(x+1,y+1)])
    for group,col,label in ((five,"#586979","Five-segment set"),(seven-five,"#772f7d","Extra two segments")):
        for idx,coords in enumerate(sorted(group)):
            x,y=project.transform(*zip(*coords))
            ax.plot([v/1000 for v in x],[v/1000 for v in y],color=col,lw=2.8,label=label if idx==0 else None)
    ax.autoscale()
    ax.set(aspect="equal",xlabel="UTM 49N easting (km)",ylabel="Northing (km)",
           title="A | Newly reachable 1 km grids")
    ax.legend(loc="best",frameon=False,fontsize=8)
    for state,col,mark in (("A_cut","#196b56","o"),("B_cut","#a74f35","x")):
        sample=[r for r in results if r["AB_state"]==state and r["scenario"]=="central"]
        marginal={r["policy"]:float(r["delivered"]) for r in grids if r["AB_state"]==state and r["scenario"]=="central"}
        bx.scatter([float(r["delivered_five"]) for r in sample],
                   [marginal.get(r["policy"],0) for r in sample],s=24,alpha=.7,c=col,marker=mark,
                   label="A unavailable" if state=="A_cut" else "B unavailable")
    bx.axhline(0,color="#789",lw=.8)
    bx.set(xlabel="Rations delivered with five segments",ylabel="Rations to newly reachable grid",
           title="B | Central flood: grid-level redistribution")
    bx.legend(frameon=False,fontsize=8)
    bx.grid(alpha=.18)
    fig.savefig(ROOT/"paper/figures/a5_extra_segments.png",dpi=250,facecolor="white")

if __name__=="__main__":
    plot()
