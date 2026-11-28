"""Audit third-hub grid totals and draw active and conditional route paths."""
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
RUN = ROOT/"runs/a5_expanded_third_backup_v3"


def read(path):
    with path.open(newline="",encoding="utf8") as f:
        return list(csv.DictReader(f))


def verify(rep):
    sums = defaultdict(lambda: np.zeros(4))
    for r in read(RUN/"dispatch_by_grid.csv"):
        d, sent = float(r["supported_demand"]), float(r["delivered"])
        assert 0 <= sent <= d+1e-5
        top = r["a4_top10"]=="True"
        sums[r["plan"],r["state"],r["scenario"]] += (d,sent,top*d,top*sent)
    assert len(sums)==len(rep["results"])==24
    for r in rep["results"]:
        demand, sent, top_demand, top_sent=sums[r["plan"],r["state"],r["scenario"]]
        np.testing.assert_allclose((demand,sent,demand-sent,top_sent/top_demand),
            (r["demand"],r["delivered"],r["gap"],r["top10_coverage"]),atol=1e-5,rtol=0)
        stocks = [250,250,0] if r["plan"]=="AB" else rep["c_stock"]
        failed = {"ready":0,"A_cut":stocks[0],"B_cut":stocks[1],"C_cut":stocks[2]}[r["state"]]
        assert sum(stocks)==500 and sent<=500-failed+1e-5
    checks=read(RUN/"central_B_diagnostics.csv")
    assert [r["cause"] for r in checks]==["disconnect_after_road_closures"]*10
    assert all(int(r["alternate_within_60min_1200m"])==0 for r in checks)


def plot(rep):
    graph=json.loads((ROOT/"runs/a4_a5_hengzhou_scenarios_v1/osm_buffered_graph.json").read_bytes())
    hubs=json.loads((ROOT/"runs/a5_expanded_backup_hubs_v1/report.json").read_bytes())["sites"]
    coords={s["site"]:[s["lon"],s["lat"]] for s in hubs}
    coords["backup_c"]=rep["c_lonlat"]
    paths=json.loads((RUN/"routes.geojson").read_bytes())["features"]
    rows=read(ROOT/"runs/a4_a5_hengzhou_expanded_v1/a4_grids_1000m.csv")
    rank_rows={int(r["priority_rank"]):r["unit_id"] for r in rows if r["scenario"]=="central"
               and r["priority_rank"] and int(r["priority_rank"])<=10}
    project=Transformer.from_crs(4326,32649,always_xy=True)

    def km(points):
        return np.column_stack(project.transform(*np.array(points).T))/1000

    road_lines=[km([graph["nodes"][str(r["a"])],graph["nodes"][str(r["b"])]]) for r in graph["roads"]]
    fig, axes=plt.subplots(1,2,figsize=(10.4,5.0),sharex=True,sharey=True)
    fig.subplots_adjust(left=.074,right=.987,top=.89,bottom=.20,wspace=.075)
    raster=ROOT/"runs/a3_hengzhou_expanded_v1/expanded_masks.tif"
    green,brown,red="#16764b","#7f4b26","#a83350"
    with rasterio.open(raster) as ds:
        domain=ds.read(ds.descriptions.index("domain")+1)==1
        wet=ds.read(ds.descriptions.index("central_new")+1)
        view=np.where(domain,np.where(wet==255,2,wet==1),0)
        extent=tuple(x/1000 for x in plotting_extent(ds))
        for ax, title, rank, tag, col in zip(axes,("A  |  C dispatches under A failure",
            "B  |  B can reach rank 5 only if X474 reopens"), (7,5),
            ("dispatch_A_cut_central","single_segment_reopen_only"),(green,brown)):
            ax.imshow(view,extent=extent,cmap=ListedColormap(["#f8fbfa","#84c7e1","#dededa"]),vmin=0,vmax=2,
                      interpolation="nearest")
            ax.add_collection(LineCollection(road_lines,color="#a6b1aa",linewidth=.55,alpha=.66,zorder=1))
            for nr,unit in rank_rows.items():
                x,y=map(int,unit.split("_")[-2:])
                ax.add_patch(Rectangle((x,y),1,1,fill=False,ec=col if nr==rank else "#624e78",
                                       lw=1.6 if nr==rank else .6,zorder=2))
                ax.annotate(str(nr),(x+.12,y+.88),va="top",color=col if nr==rank else "#534364",fontsize=9,
                            weight="bold" if nr==rank else "normal",zorder=5,
                            bbox=dict(boxstyle="square,pad=.08",fc="white",ec="none",alpha=.90))
            for item in paths:
                p=item["properties"]
                if p["kind"]==tag:
                    short=p.get("geometry_role")=="conceptual_connector"
                    ax.plot(*km(item["geometry"]["coordinates"]).T,c=col,lw=2.5,
                            ls=":" if short else "-" if tag=="dispatch_A_cut_central" else "--",zorder=3)
                if p["kind"]=="repair_only" and p.get("rank")==5:
                    seg=km(item["geometry"]["coordinates"])
                    ax.scatter(*seg.mean(axis=0),marker="X",c=red,edgecolors="white",linewidths=.55,s=72,zorder=7)
            for site,label in (("backup_a","A"),("backup_b","B"),("backup_c","C"),
                               ("eastern_temporary","East")):
                x,y=km([coords[site]])[0]
                dead=label in {"A","East"}
                color=red if dead else green if label=="C" else brown
                ax.scatter(x,y,c=color,marker="X" if dead else "^",s=67,edgecolors="white",linewidths=.6,zorder=6)
                ax.annotate(label,(x,y),xytext=(-11,-9) if label=="C" else (5,-9),
                            textcoords="offset points",color=color,weight="bold",fontsize=9)
            ax.set(xlim=(326.7,335.2),ylim=(2530.5,2537.5),aspect="equal")
            ax.set_title(title,loc="left",fontweight="bold",fontsize=11)
            ax.set_xlabel("UTM 49N easting (km)",fontsize=9)
            ax.tick_params(labelsize=8,length=2)
        axes[0].set_ylabel("UTM 49N northing (km)",fontsize=9)
    fig.legend(handles=[Patch(fc="#84c7e1",label="New inundation"),Patch(fc="#dededa",label="Unknown"),
        Line2D([],[],c=green,lw=2,label="C dispatch"),Line2D([],[],c=brown,ls="--",lw=2,label="B if reopened"),
        Line2D([],[],c="#455349",ls=":",lw=2,label="Modeled connector"),
        Line2D([],[],c=red,marker="X",ls="none",label="Failed point or X474 cut")],loc="lower center",
        ncol=3,frameon=False,fontsize=9)
    fig.savefig(ROOT/"paper/figures/a5_third_backup_routes.png",dpi=270,facecolor="white")


if __name__=="__main__":
    rep=json.loads((RUN/"summary.json").read_bytes())
    verify(rep)
    plot(rep)
    print("Verified 24 allocations, fixed inventory and ten central diagnostics.")
