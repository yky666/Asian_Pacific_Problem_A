"""Plot delivery and priority coverage across conditional road and stock policies."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
CASES=("strict","central","broad")
PLANS=("closed","x474","x474_plus_3","x474_plus_6_3")

def run():
    with (ROOT/"runs/a5_restoration_stock_v1/scenario_results.csv").open(newline="",encoding="utf8") as f:
        rows={(r["plan"],r["AB_state"],int(r["C_preposition"]),r["scenario"]):r for r in csv.DictReader(f)}
    fig,axes=plt.subplots(2,2,figsize=(9.5,5.1),layout="constrained")
    x=np.arange(4)
    for col,state in enumerate(("A_cut","B_cut")):
        ax,bx=axes[:,col]
        for q,c in ((0,"#46576c"),(67,"#238477"),(134,"#b65641")):
            ax.plot(x,[float(rows[p,state,q,"broad"]["delivered"]) for p in PLANS],
                    "o-",c=c,label=f"C {q} rations")
            for case,style in zip(CASES,("-", "--", ":")):
                bx.plot(x,[100*float(rows[p,state,q,case]["top10_coverage"]) for p in PLANS],
                        style,c=c,marker=".",lw=1.5)
        ax.set_title(f"{'A' if not col else 'B'} unavailable")
        ax.set_ylabel("Delivered in broad flood")
        bx.set_ylabel("Top-ten demand covered (%)")
        for p in (ax,bx):
            p.set_xticks(x,["Closed","X474","Five segments","Seven segments"],fontsize=8)
            p.grid(axis="y",alpha=.22)
            p.spines[["top","right"]].set_visible(False)
    axes[0,0].legend(loc="best",frameon=False,fontsize=8)
    axes[1,0].set_xlabel("Solid: strict    Dashed: central    Dotted: broad",fontsize=8)
    fig.savefig(ROOT/"paper/figures/a5_restoration_stock.png",dpi=250,facecolor="white")

if __name__=="__main__":
    run()
