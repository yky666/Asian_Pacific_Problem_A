"""Draw grade/priority maps and tested ranking sensitivity from team Q4 outputs."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
import numpy as np
import rasterio
from rasterio.plot import plotting_extent

from audit_q4_handoff import ROOT, TEAM, TARGET, read

GRADES=("#e2eee9","#a1c5b7","#e5b474","#ad593f")
INK="#203039"
MUTE="#57656a"


def cell(record):
    return tuple(map(int,record["unit_id"].rsplit("_",2)[-2:]))


def maps(ranked,seen):
    fig=plt.figure(figsize=(10,4.8),layout="constrained")
    layout=fig.add_gridspec(2,2,width_ratios=(1.35,1),height_ratios=(4,.53))
    main=fig.add_subplot(layout[0,0])
    inset=fig.add_subplot(layout[0,1])
    tiers={r["unit_id"]:int(r["G13"]) for r in ranked}
    ranks={r["unit_id"]:i for i,r in enumerate(ranked,1)}
    target_x,target_y=cell(next(r for r in ranked if r["unit_id"]==TARGET))
    with rasterio.open(ROOT/"runs/a3_hengzhou_expanded_v1/expanded_masks.tif") as ds:
        mask=ds.read(ds.descriptions.index("central_new")+1,out_shape=(ds.height//3,ds.width//3))
        ext=np.array(plotting_extent(ds))/1000
    background=np.ma.masked_where(mask!=1,mask)
    from matplotlib.colors import ListedColormap
    for ax in (main,inset):
        for row in seen:
            uid=row["unit_id"]
            x,y=cell(row)
            tier=tiers.get(uid)
            ax.add_patch(Rectangle((x,y),1,1,fc="#ececeb" if tier is None else GRADES[tier-1],
                                   ec="white",lw=.38,zorder=1))
        ax.imshow(background,extent=ext,cmap=ListedColormap(["#2b75a4"]),alpha=.65,
                  interpolation="nearest",zorder=2)
        ax.add_patch(Rectangle((target_x,target_y),1,1,fc="none",ec="#432655",lw=1.65,zorder=4))
        ax.set_aspect("equal")
        ax.tick_params(length=3,color="#a1aaaa",labelcolor=MUTE,labelsize=8)
        ax.spines[:].set_color("#bcc5c4")
        ax.set_xlabel("UTM 49N easting (km)",color=MUTE,fontsize=9)
    main.set(xlim=(312,334),ylim=(2529,2549),xticks=[314,320,326,332],
             yticks=[2530,2536,2542,2548],ylabel="UTM 49N northing (km)")
    main.add_patch(Rectangle((328.8,2531.6),5.15,4.6,fill=False,ec=INK,lw=.95,ls="--",zorder=5))
    main.set_title("A  Severity by 1 km grid",loc="left",fontweight="bold")
    inset.set(xlim=(328.8,334),ylim=(2531.6,2536.2),xticks=[329,331,333],yticks=[2532,2534,2536])
    inset.set_title("B  Eastern cluster: Q4 ranks",loc="left",fontweight="bold")
    for row in ranked:
        uid=row["unit_id"]
        if ranks[uid]<=10 or uid==TARGET:
            x,y=cell(row)
            inset.text(x+.5,y+.51,str(ranks[uid]),ha="center",va="center",zorder=6,fontsize=9,
                       color="white",fontweight="bold",
                       bbox=dict(boxstyle="round,pad=.19",fc="#432655" if uid==TARGET else INK,ec="white",lw=.55))
    legend=fig.add_subplot(layout[1,:])
    legend.axis("off")
    legend.legend(handles=[*(Patch(fc=c,label=f"Grade {n}") for n,c in zip(("I","II","III","IV"),GRADES)),
                          Patch(fc="#ececeb",label="Observed below 30%"),
                          Patch(fc="white",ec="#9da6a8",label="No valid observation"),
                          Patch(fc="#2b75a4",label="New inundation"),
                          Patch(fc="none",ec="#432655",label=f"Rank {ranks[TARGET]} / A5 audit cell")],
                 loc="center",ncol=4,fontsize=8,frameon=False)
    fig.savefig(ROOT/"paper/figures/q4_severity_atlas.png",dpi=260,facecolor="white")


def sensitivity(stats,scenarios,audit):
    fig,(a,b)=plt.subplots(1,2,figsize=(10,3.65),width_ratios=(1.28,1),layout="constrained")
    entries=[("Broad flood",scenarios["broad"]["rho"],None,7),
             ("Strict flood",scenarios["strict"]["rho"],None,8),
             ("500 m aggregated",audit["scale"]["rho"],None,audit["scale"]["top10"]),
             ("50 weight draws",stats["dir_min"],stats["dir_med"],audit["weight_draws"]["dir_top_min"]),
             ("Layer weight +/-20%",stats["w20_min"],None,audit["weight_draws"]["w20_top_min"])]
    for i,(title,value,other,n) in enumerate(entries):
        a.hlines(i,.80,value,color="#b3c3c4",lw=1.7)
        a.scatter(value,i,s=30,color="#2a6775",zorder=3)
        if other:
            a.hlines(i,value,other,color="#2a6775",lw=1.8)
            a.scatter(other,i,s=32,fc="white",ec="#2a6775",lw=1.2,zorder=3)
        a.text(1.01,i,f"{n}/10",ha="left",va="center",color=INK,fontsize=8)
    a.set(yticks=range(len(entries)),yticklabels=[e[0] for e in entries],xlim=(.80,1.063),ylim=(-.55,4.55),
          xticks=[.80,.85,.90,.95,1.0],xlabel="Spearman rank correlation")
    a.set_title("A  Rank stability",loc="left",fontweight="bold")
    a.text(1.01,4.68,"Top 10",ha="left",color=MUTE,fontsize=8)
    a.text(.02,-.19,"Open marker: median of weight draws",fontsize=8,color=MUTE,transform=a.transAxes)
    order=sorted(stats["drops"],key=stats["drops"].get,reverse=True)
    for i,name in enumerate(order):
        color={"H":"#47768e","E":"#a95d42","C":"#518674"}[name[0]]
        b.barh(i,1-stats["drops"][name],height=.63,color=color)
    b.set(yticks=range(len(order)),yticklabels=order,xlim=(0,.0555),xlabel="Rank correlation loss")
    b.set_title("B  Leave-one-indicator-out",loc="left",fontweight="bold")
    for ax in (a,b):
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(axis="both",labelsize=8,length=0)
        ax.grid(axis="x",color="#e2e9e8",lw=.7)
        ax.set_axisbelow(True)
    fig.savefig(ROOT/"paper/figures/q4_sensitivity.png",dpi=260,facecolor="white")


if __name__=="__main__":
    maps(read(TEAM/"q4_model_13.csv"),read(TEAM/"q4_units_v3.csv"))
    load=lambda name:json.loads((TEAM/name).read_text(encoding="utf-8-sig"))
    audit=load("handoff_audit.json")
    sensitivity(load("model13_stats.json"),audit["scenario_replay"],audit)
