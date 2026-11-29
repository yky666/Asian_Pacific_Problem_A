"""Plot grid floor feasibility and who supplies the diverted rations."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/"runs/a5_grid6_floor_v1"

def read(name):
    with (RUN/name).open(newline="",encoding="utf8") as f:
        return list(csv.DictReader(f))

def main():
    cases=read("outcomes.csv")
    chosen=[r for r in cases if r["policy"]=="67_0_33_24_10" and r["AB_state"]=="A_cut"]
    fig,(a,b)=plt.subplots(1,2,figsize=(9.4,3.45),layout="constrained")
    names=["25","50","75","Full demand"]
    x=np.arange(4)
    colors={"strict":"#386789","central":"#237a5a","broad":"#a65b40"}
    for case,color in colors.items():
        s=[r for r in chosen if r["plan"]=="x474_plus_6_3" and r["scenario"]==case]
        a.plot(x,[float(r["target_delivered"]) for r in s],"o-",color=color,label=case.title())
        a.plot(x,[float(r["requested"]) for r in s],":",color=color,alpha=.65,lw=1)
    a.axhline(0,c="#585d67",ls="--",lw=1,label="Five segments")
    a.set(xticks=x,xticklabels=names,ylabel="Rations",title="A | Target delivery under A failure")
    a.legend(frameon=False,fontsize=8,title="Dotted: requested")
    other=read("reduced_grids.csv")
    groups={}
    for r in other:
        if (r["scenario"],r["level"],r["plan"],r["policy"],r["AB_state"])==(
                "central","full","x474_plus_6_3","134_0_67_57_10","A_cut"):
            groups[r["unit_id"].removeprefix("utm49_1000_")]=-float(r["change"])
    if groups:
        b.barh(list(groups),list(groups.values()),color="#946491")
    else:
        b.text(.5,.5,"No reductions in this example",transform=b.transAxes,ha="center")
    b.set(xlabel="Reduction in allocated rations",title="B | Displaced deliveries, central flood")
    b.tick_params(axis="y",labelsize=8)
    for ax in (a,b):
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="x" if ax is b else "y",alpha=.23)
    fig.savefig(ROOT/"paper/figures/a5_grid6_floor.png",dpi=250,facecolor="white")

if __name__=="__main__":
    main()
