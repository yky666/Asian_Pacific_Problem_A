"""Plot the C releasable-stock threshold and its priority tradeoff."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT/"runs/a5_expanded_partial_c_v1"
COLORS = {100:"#ad6439",125:"#32729b",134:"#18785a",150:"#765996"}


def run():
    with (RUN/"scenario_results.csv").open(newline="",encoding="utf8") as stream:
        rows=list(csv.DictReader(stream))
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10,3.5),layout="constrained")
    for dose,color in COLORS.items():
        subset=[r for r in rows if r["mode"]=="partial" and r["C_planned"]==str(dose)
                and r["AB_state"]=="A_cut"]
        for k,road in enumerate(("closed","confirmed_open")):
            data={int(r["C_releasable"]):r for r in subset if r["x474"]==road and r["scenario"]=="central"}
            x=sorted(data)
            bx.plot(x,[100*float(data[q]["top10_coverage"]) for q in x],c=color,
                    ls="-" if k==0 else "--",lw=1.45,label=f"C plan {dose}" if k==0 else None)
        broad={int(r["C_releasable"]):float(r["gap"]) for r in subset
               if r["x474"]=="closed" and r["scenario"]=="broad"}
        x=sorted(broad)
        ax.plot(x,[broad[q] for q in x],c=color,lw=1.55)
        ax.scatter(x[-1],broad[x[-1]],c=color,s=14)
    fallback=next(r for r in rows if r["mode"]=="early_AB" and r["x474"]=="closed"
                  and r["AB_state"]=="A_cut" and r["scenario"]=="broad")
    ax.axhline(float(fallback["gap"]),c="#384b60",ls=":",lw=1.2,label="Early A/B fallback")
    ax.set(title="A | Worst gap with A cut and X474 closed",ylabel="Unmet ration equivalents")
    ax.legend(frameon=False,fontsize=8)
    bx.set(title="B | Central priority coverage with A cut",ylabel="Top-ten ration coverage (%)")
    bx.legend(frameon=False,fontsize=8,loc="upper left",title="Solid: closed / Dash: open",title_fontsize=8)
    for p in (ax,bx):
        p.set_xlabel("Rations releasable at C")
        p.grid(axis="y",alpha=.24)
        p.spines[["top","right"]].set_visible(False)
    fig.savefig(ROOT/"paper/figures/a5_partial_c.png",dpi=270,facecolor="white")


if __name__=="__main__":
    run()
