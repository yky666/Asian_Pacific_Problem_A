"""Map candidate grid-six road and boat legs and conditional allocations."""
from pathlib import Path
import csv
import json
import sys

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
from pyproj import Transformer
from rasterio.transform import array_bounds

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/data"))
from replay_a5_dry_handoff import screen
from replay_a5_grid6_boat import BOUNDS, CASES, prepare_water

RUN = ROOT / "runs/a5_grid6_boat_v2"
POLICY = "134_0_67_57_10"
PROJECT = Transformer.from_crs(4326, 32649, always_xy=True)


def main():
    raster, screens = screen(ROOT, BOUNDS)
    water = prepare_water(raster, screens)
    features = json.loads((RUN / "routes.geojson").read_bytes())["features"]
    with (RUN / "outcomes.csv").open(newline="", encoding="utf8") as f:
        delivery = {(r["AB_state"],r["scenario"],r["profile"],int(r["throughput"])):
                    float(r["grid_delivered"]) for r in csv.DictReader(f)
                    if r["policy"]==POLICY and r["level"]=="full"}
    route_xy = [np.column_stack(PROJECT.transform(*np.array(f["geometry"]["coordinates"]).T))
                for f in features if f["properties"]["AB_state"]=="B_cut" and
                f["properties"]["profile"]=="ready_transfer"]
    all_xy=np.vstack([[[331000,2533000],[332000,2534000]], *route_xy])
    left,bottom=all_xy.min(axis=0)-260
    right,top=all_xy.max(axis=0)+260
    fig = plt.figure(figsize=(10,5.55), layout="constrained")
    gs = fig.add_gridspec(3,3,height_ratios=(2.9,.26,1.7))
    mode_color = {"vehicle":"#394949","launch":"#b23752","boat":"#b23752","receive":"#614580"}
    for i, case in enumerate(CASES):
        ax = fig.add_subplot(gs[0,i])
        transform, dry, _, terminal, _, _ = screens[case]
        wet = water[case][0]
        west,south,east,north = array_bounds(*dry.shape,transform)
        adr = np.select((terminal, wet, dry),(3,2,1),default=0)
        ax.imshow(adr,extent=(west,east,south,north),interpolation="nearest",vmin=0,vmax=3,
                  cmap=ListedColormap(["#c6c7c9","#f5f2e9","#96b4c5","#c0d7a9"]))
        ax.add_patch(Rectangle((331000,2533000),1000,1000,fill=False,lw=1.15,ec="#293941"))
        sel = [f for f in features if (f["properties"]["scenario"],f["properties"]["AB_state"],
                                        f["properties"]["profile"])==(case,"B_cut","ready_transfer")]
        for f in sel:
            meta=f["properties"]
            x,y=PROJECT.transform(*np.array(f["geometry"]["coordinates"]).T)
            kind=meta["kind"]
            ax.plot(x,y,c=mode_color[kind],lw=1.6,ls="--" if kind in ("launch","receive") else "-")
            if kind=="boat":
                ax.scatter([x[0],x[-1]],[y[0],y[-1]],s=23,facecolor="white",edgecolor="#b23752",zorder=4)
                ax.annotate(meta["hub"]+" launch",(x[0],y[0]),(4,-12),textcoords="offset points",fontsize=8)
                ax.annotate("Land",(x[-1],y[-1]),(-4,7),ha="right",textcoords="offset points",fontsize=8)
        ax.set(title=case.title(),xlim=(left,right),ylim=(bottom,top),xticks=[],yticks=[])
        ax.spines[:].set_color("#a6b0b2")
        ax.plot([left+110,left+610],[bottom+110]*2,c="#293941",lw=2)
        ax.text(left+360,bottom+175,"500 m",ha="center",fontsize=7)
        if not sel:
            ax.text(.97,.96,"No independent route",transform=ax.transAxes,ha="right",va="top",fontsize=8,
                    bbox=dict(facecolor="white",edgecolor="none",alpha=.85,pad=2))
    key=fig.add_subplot(gs[1,:])
    key.axis("off")
    key.legend(handles=[Patch(color="#96b4c5",label="Modeled water"),Patch(color="#c6c7c9",label="Unknown"),
        Patch(color="#c0d7a9",label="Receiving cells"),Line2D([],[],color=mode_color["vehicle"],label="Vehicle"),
        Line2D([],[],color=mode_color["boat"],label="Boat"),Line2D([],[],color=mode_color["receive"],ls="--",label="Bank transfer")],
        loc="center",ncols=6,frameon=False,fontsize=8)
    policies=(("dry",0),("nominal",25),("nominal",50),("nominal",75),("ready_transfer",75))
    for j,state in enumerate(("AB_ready","A_cut","B_cut")):
        ax=fig.add_subplot(gs[2,j])
        for k,(case,color) in enumerate(zip(CASES,("#4d7490","#3b7865","#ac624c"))):
            q=[delivery[state,case,profile,cap] for profile,cap in policies]
            x=np.arange(len(q))+(k-1)*.22
            ax.bar(x,q,.2,color=color,label=case.title())
            ax.plot(x,np.maximum(q,.03),"_",ms=4,ls="none",color=color)
        ax.set(title=("Both hubs available","A unavailable","B unavailable")[j],
               ylim=(0,83),xticks=np.arange(len(policies)),xticklabels=["Dry","N25","N50","N75","R75"])
        ax.grid(axis="y",color="#dbe0df",lw=.65)
        ax.set_axisbelow(True)
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        if j==0:
            ax.set_ylabel("Grid delivery (rations)",fontsize=9)
        if j==2:
            ax.legend(frameon=False,fontsize=7,loc="upper left")
    fig.savefig(ROOT/"paper/figures/a5_grid6_boat.png",dpi=250,facecolor="white")


if __name__=="__main__":
    main()
