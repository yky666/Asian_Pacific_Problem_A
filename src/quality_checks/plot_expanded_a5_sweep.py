"""Plot dose and trapped-stock trade-offs after checking every saved dispatch."""

from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT/"runs/a5_expanded_preposition_sweep_v1"
KEYS = ("network","planned_east","state","loss_pct","scenario")


def records(name):
    with (RUN/name).open(newline="",encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main():
    totals, high, demand, top_demand = (defaultdict(float) for _ in range(4))
    dispatch = records("dispatch_by_grid.csv")
    detailed = records("scenario_results.csv")
    for row in dispatch:
        key = tuple(row[k] for k in KEYS)
        amt,d = float(row["delivered"]),float(row["supported_demand"])
        assert -1e-7 <= amt <= d+1e-5
        totals[key] += amt
        demand[key] += d
        if row["a4_top10"]=="True":
            high[key] += amt
            top_demand[key] += d
    meta = json.loads((RUN/"summary.json").read_bytes())
    assert len(totals)==len(detailed)==meta["scenario_rows"] and len(dispatch)==meta["dispatch_rows"]
    lookup = {tuple(r[k] for k in KEYS):r for r in detailed}
    for key,row in lookup.items():
        trapped = int(row["stock_trapped"])
        assert trapped+int(row["stock_east_releasable"])+int(row["stock_southeast"])==500
        assert totals[key]<=500-trapped+1e-5
        np.testing.assert_allclose([totals[key],demand[key]-totals[key],high[key]/top_demand[key]],
                                   [float(row[k]) for k in ("delivered","gap","top10_coverage")],atol=1e-5,rtol=0)
        base = lookup[("wet_closure",*key[1:])]
        np.testing.assert_allclose([float(row[k]) for k in ("coverage","gap","top10_coverage")],
                                   [float(base[k]) for k in ("coverage","gap","top10_coverage")],atol=1e-7,rtol=0)
    baseline = lookup["wet_closure","0","success","0","broad"]
    original_gap = float(baseline["gap"])
    worst = records("worst_cases.csv")
    for row in worst:
        scenario = [lookup[tuple(row[k] for k in KEYS[:-1])+(case,)] for case in ("strict","central","broad")]
        np.testing.assert_allclose(float(row["worst_gap"]),max(float(item["gap"]) for item in scenario),atol=1e-7)
        np.testing.assert_allclose(float(row["worst_top10"]),min(float(item["top10_coverage"]) for item in scenario),atol=1e-7)
        np.testing.assert_allclose(float(row["worst_gap"])-original_gap,int(row["stock_trapped"]),atol=1e-6)

    # The two networks give the same displayed metrics within tolerance.
    amounts = meta["planned_east_rations"]
    fig,(gap,top) = plt.subplots(1,2,figsize=(7.65,2.55))
    shades = ["#18768a","#c8993a","#af692d","#864721","#62351c"]
    for p,color in zip((0,25,50,75,100),shades,strict=True):
        values = [baseline]+[lookup["wet_closure",str(a),"trapped" if p else "success",str(p),"broad"]
                             for a in amounts[1:]]
        gap.plot(amounts,[float(r["gap"])-original_gap for r in values],marker="o",ms=3,lw=1.35,color=color)
        top.plot(amounts,[100*float(r["top10_coverage"]) for r in values],marker="o",ms=3,lw=1.35,
                 color=color,label=f"{p}%")
    for ax,title,y in ((gap,"A  |  Worst shortfall","Additional unmet rations"),
                       (top,"B  |  Broad top-ten coverage","Top-ten ration coverage (%)")):
        ax.set_title(title,loc="left",fontsize=10,fontweight="bold")
        ax.set(xlabel="Planned eastern stock (rations)",ylabel=y,xticks=[0,25,50,75,100,125,150])
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",color="#e5e9ec",lw=.7)
        ax.tick_params(labelsize=8)
    top.axhline(100*float(baseline["top10_coverage"]),lw=1,ls="--",color="#1e2933",zorder=0,label="Early fallback")
    fig.legend(*top.get_legend_handles_labels(),loc="lower center",frameon=False,ncol=6,fontsize=8,title="Share trapped after transfer")
    fig.subplots_adjust(left=.09,right=.98,top=.89,bottom=.32,wspace=.43)
    fig.savefig(ROOT/"paper/figures/a5_expanded_preposition_sweep.png",dpi=320,facecolor="white")
    print(f"Verified {len(worst)} inventory states, {len(totals)} scenarios and {len(dispatch)} dispatch rows.")


if __name__ == "__main__":
    main()
