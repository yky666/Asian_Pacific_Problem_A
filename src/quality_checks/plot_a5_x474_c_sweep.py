"""Verify the X474 and C sweep and render the decision tradeoffs."""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/"runs/a5_expanded_x474_c_sweep_v2"
KEY=("x474","AB_state","C_state","C_planned","scenario")


def read(name):
    with (RUN/name).open(newline="",encoding="utf8") as f:
        return list(csv.DictReader(f))


def run():
    rows=read("scenario_results.csv")
    totals=defaultdict(lambda:np.zeros(4))
    for r in read("dispatch_by_grid.csv"):
        d,s=float(r["supported_demand"]),float(r["delivered"])
        assert 0<=s<=d+1e-5
        top=r["a4_top10"]=="True"
        totals[tuple(r[k] for k in KEY)]+=(d,s,top*d,top*s)
    assert len(rows)==len(totals)==900
    for r in rows:
        d,s,dt,st=totals[tuple(r[k] for k in KEY)]
        stock=sum(int(r[k]) for k in ("A_placed","B_placed","C_placed"))
        inaccessible=sum(int(r[k]) for k in ("at_staging","trapped_C","trapped_AB"))
        assert stock==500 and s<=stock-inaccessible+1e-5
        np.testing.assert_allclose((d,s,d-s,st/dt),[float(r[k]) for k in
                                   ("demand","delivered","gap","top10_coverage")],atol=1e-5,rtol=0)

    doses=sorted({int(r["C_planned"]) for r in rows})
    def select(dose,road,states):
        return [r for r in rows if int(r["C_planned"])==dose and r["x474"]==road and r["C_state"] in states]

    fig,(ax,bx)=plt.subplots(1,2,figsize=(9.8,3.55),layout="constrained")
    success=[max(float(r["gap"]) for r in select(q,"closed",{"received"})) for q in doses]
    fail=[max(float(r["gap"]) for r in select(q,"closed",{"no_receipt","outbound_cut"})) for q in doses]
    for label, y, style, color in (("C received",success,"o-","#197052"),
                                    ("C unavailable after commitment",fail,"s--","#ac5035")):
        ax.plot(doses,y,style,c=color,lw=1.65,ms=3.5,label=label)
    ax.axhline(success[0],color="#516175",lw=1,ls=":",label="A/B early fallback")
    index=int(np.argmin(success))
    ax.annotate(f"{doses[index]} rations", (doses[index],success[index]), xytext=(12,-3),
                textcoords="offset points",fontsize=9,color="#12563e")
    ax.set(title="A  |  Worst gap with X474 closed", ylabel="Unmet ration equivalents",
           xlabel="Rations planned at C")
    ax.legend(fontsize=8,frameon=False,loc="upper left")
    for road,color,label in (("closed","#305c88","X474 closed"),("confirmed_open","#197052","X474 open (conditional)")):
        def pct(q,state):
            return 100*float(next(r["top10_coverage"] for r in select(q,road,{state})
                                  if r["AB_state"]=="A_cut" and r["scenario"]=="central"))
        bx.plot(doses,[pct(q,"received") for q in doses],"o-",c=color,lw=1.65,ms=3.5,label=label)
        bx.plot(doses,[pct(q,"outbound_cut") for q in doses],ls="--",c=color,lw=1)
    bx.set(title="B  |  Central top ten with A cut",ylabel="Top-ten ration coverage (%)",
           xlabel="Rations planned at C")
    bx.legend(fontsize=8,frameon=False,loc="upper left",title="Dash: C cut",title_fontsize=8)
    for panel in (ax,bx):
        panel.grid(axis="y",alpha=.25)
        panel.spines[["right","top"]].set_visible(False)
    fig.savefig(ROOT/"paper/figures/a5_x474_c_sweep.png",dpi=270,facecolor="white")
    print("Verified all 900 allocation rows against grid dispatch and stock custody.")


if __name__=="__main__":
    run()
