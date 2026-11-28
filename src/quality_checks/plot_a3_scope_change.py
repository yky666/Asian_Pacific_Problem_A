"""Compare the A3 core and expanded water-balance scenarios."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]


def main():
    paper = ROOT/"paper"
    core = json.loads((paper/"numeric_audit.json").read_bytes())["scenario_chain"]
    expanded = json.loads((ROOT/"runs/a3_hengzhou_expanded_v1/coverage.json").read_bytes())["scenarios"]
    cases = ("strict","central","broad")
    observed = core["central"]["valid_km2"]
    total_observed = expanded["central"]["extended"]["valid_km2"]
    fig,axes = plt.subplots(1,2,figsize=(7.8,2.55),sharey=True)
    for ax,key,title in zip(axes,("new_km2","net_km2"),("A  |  New inundation","B  |  Net water-area increase"),strict=True):
        old = np.array([core[case][key] for case in cases])
        outside = np.array([expanded[case]["additional"][key] for case in cases])
        total = np.array([expanded[case]["extended"][key] for case in cases])
        np.testing.assert_allclose(old+outside,total,atol=1e-6,rtol=0)
        y = np.arange(3)
        left = ax.barh(y,old,color="#256d88",height=.60,label="Within original box")
        right = ax.barh(y,outside,left=old,color="#8bb7ba",height=.60,label="Added by expansion")
        ax.bar_label(right,labels=[f"{v:.2f}" for v in total],padding=4,fontsize=8)
        ax.set(yticks=y,yticklabels=[v.title() for v in cases],xlim=(0,66),xlabel="Area (km²)")
        ax.set_title(title,loc="left",fontsize=10,fontweight="bold")
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(labelsize=8,length=0)
        ax.grid(axis="x",color="#e4e8ea",lw=.6)
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    fig.text(.09,.95,f"Common valid radar area  {observed:.2f} → {total_observed:.2f} km²",
             color="#273c4d",fontweight="semibold",fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=2,frameon=False,fontsize=8)
    fig.subplots_adjust(left=.10,right=.98,top=.74,bottom=.31,wspace=.15)
    fig.savefig(paper/"figures/a3_scope_change.png",dpi=320,facecolor="white")


if __name__ == "__main__":
    main()
