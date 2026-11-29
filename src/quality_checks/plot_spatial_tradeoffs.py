"""Render quantitative three-dimensional views from archived A4 and A5 results."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib import colors
from matplotlib.patches import Patch
import numpy as np

from audit_q4_handoff import ROOT, TEAM, TARGET, read
from plot_expanded_a5_sweep import records
from plot_q4_delivery import GRADES, cell

INK = "#243641"
MUTE = "#52666e"
PANEL = "#f2f5f5"


def clean_3d(ax):
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor(PANEL)
        axis.pane.set_edgecolor("#d9e0df")
    ax.set_proj_type("ortho")
    ax.tick_params(labelsize=8, pad=0)


def severity():
    ranked = read(TEAM / "q4_model_13.csv")
    seen = read(TEAM / "q4_units_v3.csv")
    ranks = {r["unit_id"]:i for i,r in enumerate(ranked,1)}
    domain = lambda r: 328 <= cell(r)[0] <= 333 and 2531 <= cell(r)[1] <= 2536
    rows = [r for r in ranked if domain(r)]
    coords = np.asarray([cell(r) for r in rows])
    height = np.asarray([float(r["DSI13"]) for r in rows])
    fig = plt.figure(figsize=(9.8, 4.0))
    ax = fig.add_axes([.00,.055,.73,.92], projection="3d")
    unknown = [cell(r) for r in seen if domain(r) and r["unit_id"] not in ranks]
    if unknown:
        xy = np.asarray(unknown)
        ax.bar3d(*xy.T,np.zeros(len(xy)),.91,.91,np.zeros(len(xy)),color="#d7dddd",shade=False)
    palette = [GRADES[int(r["G13"])-1] for r in rows]
    ax.bar3d(*coords.T,np.zeros(len(rows)),.83,.83,height,color=palette,edgecolor="#ffffff",
             linewidth=.35,shade=True)
    for row,(x,y),value in zip(rows,coords,height,strict=True):
        rank = ranks[row["unit_id"]]
        if rank in (1,6,14):
            ax.text(x+.42,y+.42,value+.025,str(rank),ha="center",va="bottom",fontsize=8,
                    color="#542e64",fontweight="bold",zorder=12,
                    path_effects=[patheffects.withStroke(linewidth=2,foreground="white")])
    ax.set(xlim=(328,334),ylim=(2531,2537),zlim=(0,.91),xticks=[328,330,332],
           yticks=[2531,2533,2535,2537],zticks=[0,.2,.4,.6,.8],
           xlabel="Easting (km)",ylabel="Northing (km)",zlabel="DSI")
    ax.view_init(elev=34,azim=-67)
    ax.set_box_aspect((1,1,.56))
    clean_3d(ax)
    side=fig.add_axes([.70,.16,.29,.76])
    side.axis("off")
    side.text(0,.98,"Eastern cluster",fontsize=13,fontweight="bold",color=INK,va="top")
    side.text(0,.88,"UTM 49N  |  One prism per 1 km cell",fontsize=9,color=MUTE,va="top")
    for y,rank in ((.73,1),(.58,6),(.43,14)):
        r=ranked[rank-1]
        x,north=cell(r)
        side.text(0,y,f"Rank {rank}    {x}_{north}",fontsize=10,fontweight="bold",color=INK,va="top")
        side.text(0,y-.067,f"DSI {float(r['DSI13']):.3f}",fontsize=9,color=MUTE,va="top")
    side.legend(handles=[Patch(fc=c,label=f"Grade {g}") for c,g in zip(GRADES,("I","II","III","IV"))]
                +[Patch(fc="#d7dddd",label="Below support threshold")],loc="lower left",
                bbox_to_anchor=(-.02,-.11),frameon=False,fontsize=8,ncol=2,columnspacing=.8,handlelength=1.15)
    fig.savefig(ROOT/"paper/figures/q4_dsi_relief.png",dpi=300,facecolor="white")
    plt.close(fig)


def preposition():
    selection = {(int(r["planned_east"]),int(r["loss_pct"])):r for r in records("scenario_results.csv")
                 if r["network"]=="wet_closure" and r["scenario"]=="broad" and r["state"] in ("success","trapped")}
    batches = np.arange(0,151,25)
    shares = np.arange(0,101,25)
    baseline=selection[0,0]
    field=np.zeros((len(shares),len(batches)))
    coverage=np.zeros_like(field)
    for i,share in enumerate(shares):
        for j,batch in enumerate(batches):
            r=selection[int(batch),int(share)] if batch else baseline
            field[i,j]=float(r["gap"])-float(baseline["gap"])
            coverage[i,j]=100*float(r["top10_coverage"])
            assert abs(field[i,j]-int(r["stock_trapped"]))<1e-6
    np.testing.assert_allclose([coverage[0,0],coverage[0,-1],coverage[1,-1]],[5.70,11.51,10.04],atol=.005)

    fig=plt.figure(figsize=(10,3.4))
    ax=fig.add_axes([.01,.085,.48,.82],projection="3d")
    cc,rr=np.meshgrid(np.arange(len(batches)),np.arange(len(shares)))
    cmap=matplotlib.colormaps["YlOrBr"]
    heights=np.maximum(field.ravel(),0)
    ax.bar3d(cc.ravel()-.33,rr.ravel()-.33,np.zeros(field.size),.66,.66,heights,
             color=cmap(.25+.64*heights/150),edgecolor="#ffffff",linewidth=.26,shade=True)
    zero=heights<1e-6
    ax.scatter(cc.ravel()[zero],rr.ravel()[zero],np.zeros(zero.sum())+.4,s=8,color="#627883",depthshade=False)
    ax.set(xlim=(-.5,6.5),ylim=(-.5,4.5),zlim=(0,150),xticks=np.arange(7),xticklabels=batches,
           yticks=np.arange(5),yticklabels=shares,zticks=[0,50,100,150],
           xlabel="Eastern stock (rations)",ylabel="Trapped share (%)")
    ax.view_init(elev=29,azim=-59)
    ax.set_box_aspect((1.5,1,.8))
    clean_3d(ax)
    heat=fig.add_axes([.555,.20,.403,.64])
    heat.pcolormesh(np.arange(8)-.5,np.arange(6)-.5,coverage,cmap="GnBu",norm=colors.Normalize(5.2,12))
    heat.invert_yaxis()
    for r,c in np.ndindex(coverage.shape):
        value=coverage[r,c]
        heat.text(c,r,f"{value:.2f}",ha="center",va="center",
                  color="white" if value>=9.6 else INK,fontsize=11,fontweight="bold" if c==6 else "normal")
    heat.set(xticks=np.arange(7),xticklabels=batches,yticks=np.arange(5),yticklabels=shares,
             xlabel="Eastern stock (rations)",ylabel="Trapped share (%)")
    heat.tick_params(labelsize=8,length=0)
    heat.spines[:].set_visible(False)
    heat.set_xticks(np.arange(-.5,7,1),minor=True)
    heat.set_yticks(np.arange(-.5,5,1),minor=True)
    heat.grid(which="minor",color="white",lw=1)
    heat.tick_params(which="minor",bottom=False,left=False)
    fig.text(.06,.926,"A   Added worst shortfall (rations)",fontsize=11,fontweight="bold",color=INK)
    fig.text(.555,.926,"B   Broad top-ten coverage (%)",fontsize=11,fontweight="bold",color=INK)
    fig.savefig(ROOT/"paper/figures/a5_preposition_matrix.png",dpi=300,facecolor="white")
    fig.savefig(ROOT/"paper/figures/a5_preposition_matrix.pdf",facecolor="white",
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    severity()
    preposition()
