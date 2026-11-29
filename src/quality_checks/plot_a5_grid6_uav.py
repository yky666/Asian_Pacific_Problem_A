"""Render the conditional A air link and fixed-stock compound stress."""
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.collections import LineCollection
import numpy as np
from pyproj import Transformer
from rasterio.transform import array_bounds

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src/data"))
from replay_a5_grid6_uav import BOUNDS, CASES, choices, screen

RUN=ROOT/"runs/a5_grid6_uav_v1"
POLICY="134_0_67_57_10"


def main():
    _,maps=screen(ROOT,BOUNDS)
    transform,common,_,_,_,_,_,_=choices(ROOT)
    f=json.loads((RUN/"routes.geojson").read_bytes())["features"]
    converter=Transformer.from_crs(4326,32649,always_xy=True)
    sites=[p for p in f if p["properties"]["kind"].startswith("uav") and p["properties"]["road"]=="G209_closed"]
    osm=json.loads((ROOT/"runs/a4_a5_hengzhou_scenarios_v1/osm_buffered_graph.json").read_bytes())
    with (RUN/"G209_edges.csv").open(newline="",encoding="utf8") as src:
        pairs=list(csv.DictReader(src))
    with (RUN/"outcomes.csv").open(newline="",encoding="utf8") as src:
        data={(r["road"],r["AB_state"],r["C_banks"],r["scenario"],r["mode"],int(r["capacity"])):r
              for r in csv.DictReader(src) if r["policy"]==POLICY}
    def xy(coords):
        return np.column_stack(converter.transform(*np.array(coords).T))
    roads=[xy([osm["nodes"][p["u"]],osm["nodes"][p["v"]]]) for p in pairs]
    bounds=array_bounds(*common.shape,transform)
    fig=plt.figure(figsize=(10,5.05),layout="constrained")
    g=fig.add_gridspec(3,3,height_ratios=(2.75,.3,1.65))
    palette=("#426e89","#347b64","#ba7351")
    for col,(case,color) in enumerate(zip(CASES,palette)):
        ax=fig.add_subplot(g[0,col])
        t,dry,clear,terminal,*_=maps[case]
        idx=np.where(terminal,2,np.where(dry,1,0))
        w,s,e,n=bounds
        ax.imshow(idx,extent=(w,e,s,n),interpolation="nearest",vmin=0,vmax=2,
                  cmap=ListedColormap(["#a9bfce","#f4f0e7","#c5d9b5"]))
        ax.add_collection(LineCollection(roads,colors="#766849",linewidths=1,linestyles="dotted"))
        ax.add_patch(Rectangle((331000,2533000),1000,1000,fill=False,lw=1.05,ec="#273c45"))
        for p in sites:
            trace=xy(p["geometry"]["coordinates"])
            air=p["properties"]["kind"]=="uav_transfer"
            ax.plot(*trace.T,ls="--" if air else "-",lw=1.8,c="#a73753")
            if air:
                ax.scatter(*trace.T,s=23,fc="white",ec="#a73753",zorder=4)
                ax.annotate("A launch",trace[0],(-3,-12),ha="right",textcoords="offset points",fontsize=8)
                ax.annotate("Receive",trace[1],(-4,7),ha="right",textcoords="offset points",fontsize=8)
        ax.set(title=case.title(),xlim=(330550,334000),ylim=(2531120,2534450),xticks=[],yticks=[])
        ax.plot([330720,331220],[2531280]*2,color="#263840",lw=2)
        ax.text(330970,2531360,"500 m",ha="center",fontsize=7)
        ax.spines[:].set_color("#919e9d")
    legend=fig.add_subplot(g[1,:]);legend.axis("off")
    legend.legend(handles=[Patch(color="#a9bfce",label="Water or unknown"),Patch(color="#c5d9b5",label="Dry receiving area"),
                           Line2D([],[],color="#766849",ls=":",label="G209 under stress"),
                           Line2D([],[],color="#a73753",ls="--",label="Air distance proxy")],
                  loc="center",ncols=4,frameon=False,fontsize=8)
    lines=[("archived","B_cut","ready"),("G209_closed","B_cut","not_ready"),("G209_closed","A_cut","not_ready")]
    captions=["B unavailable","B unavailable · compound stress","A unavailable · compound stress"]
    for col,(regime,title) in enumerate(zip(lines,captions)):
        ax=fig.add_subplot(g[2,col])
        kinds=(("land",0),("boat",75),("air",25),("air",50),("air",75))
        for i,(case,color) in enumerate(zip(CASES,palette)):
            quantities=[float(data[*regime,case,mode,limit]["grid_delivered"]) for mode,limit in kinds]
            pos=np.arange(len(kinds))+(i-1)*.23
            ax.bar(pos,quantities,width=.21,color=color,label=case.title())
            ax.plot(pos,np.maximum(quantities,.05),"_",ls="none",ms=4,color=color)
        ax.set(title=title,ylim=(0,85),xticks=np.arange(len(kinds)),
               xticklabels=["Land","Boat","Air 25","Air 50","Air 75"])
        ax.grid(axis="y",alpha=.22);ax.set_axisbelow(True)
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        if col==0:ax.set_ylabel("Target delivery (rations)",fontsize=9)
        if col==2:ax.legend(frameon=False,fontsize=7,loc="upper right")
    fig.savefig(ROOT/"paper/figures/a5_grid6_uav.png",dpi=250,facecolor="white")


if __name__=="__main__":
    main()
