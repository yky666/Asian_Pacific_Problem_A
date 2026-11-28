"""Replay A5 stock commitments with early cancellation and post-transfer inventory loss."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from optimize_a5_robust_stock import CASES, optimize, prepare_problem
from allocate_a5_scenarios import write_csv


STATES = ("preposition_succeeds","cannot_preposition_before_departure","inventory_trapped_after_road_cut")


def base_stocks(reference, names):
    """Place older plan vectors on the same site order without changing quantities."""
    def align(key):
        item=reference["plan_results"][key]
        distribution=dict(zip(item["site_order"],item["stock"],strict=True))
        return np.array([distribution.get(k,0) for k in names],dtype=int)
    return align("robust_with_both"),align("robust_original"),align("prior_rebalance")


def run(graph_path,settings,a4,water,grid,alternatives,cover,dem,reference,out):
    cfg,data,matrix,_,_,names,*_=prepare_problem(graph_path,settings,a4,water,grid,alternatives,cover,dem)
    staged,reserve,fallback=base_stocks(json.loads(reference.read_bytes()),names)
    index=names.index("temporary_2")
    staged_lost=int(staged[index])
    budget=cfg["main_supply_equivalents"]
    # On early cancellation all cargo is still controllable at its original
    # entrances. This proposed release avoids promising physical transfers later.
    early_origin_release=fallback-staged
    if (staged_lost!=150 or early_origin_release[index]!=-staged_lost
            or np.any(early_origin_release[:3]<0) or np.any(reserve[3:]) or np.any(fallback[3:])):
        raise ValueError("Reference plans no longer match the modeled 150-ration transfer")
    dry_costs={}
    for k,costs in matrix.items():
        dry_costs[k]=costs.copy()
        dry_costs[k][index,:]=np.inf
    half=staged.copy()
    half[index]=staged_lost//2
    sources=early_origin_release[:3]
    held=sources//2
    held[int(np.argmax(sources%2))]+=staged_lost-half[index]-int(held.sum())
    half[:3]+=held
    if half.sum()!=budget:
        raise ValueError("Invalid half-preposition sensitivity stock")
    policies={"preposition_150_with_early_fallback":staged,
              "hold_mobile_reserve_at_original_sites":reserve,
              "original_three_site_fallback":fallback,
              "partial_preposition_75_sensitivity":half}
    scenarios=[]; grid_rows=[]; contingency=[]; summaries=defaultdict(list)
    free={k:0 for k in CASES}
    cache={}
    for name, planned in policies.items():
        for state in STATES:
            moved=int(planned[index])
            actual=planned if state!=STATES[1] or not moved else fallback
            lost=moved if state==STATES[2] else 0
            costs=dry_costs if state==STATES[2] else matrix
            if actual.sum()!=budget or lost<0:
                raise ValueError("Stock conservation failed across the timing branch")
            if lost and not all(np.isinf(c[index]).all() for c in costs.values()):
                raise ValueError("Trapped stock is still available in a dispatch graph")
            key=(tuple(int(v) for v in actual),bool(lost))
            if key not in cache:
                cache[key]=optimize(data,costs,actual,free,cfg)
            result,by_grid=cache[key]
            contingency.append(dict(policy=name,state=state,physical_stock=actual.tolist(),
                      usable_inventory=budget-lost,trapped_inventory=lost,
                      late_disposition=("redispatch_remaining_at_original_entrances_only" if lost
                          else "regular_dispatch_from_eligible_stock"),
                      early_redistribution_at_original_entrances=bool(state==STATES[1] and moved)))
            for scenario,row in result["scenarios"].items():
                if row["delivered"]>budget-lost+1e-6:
                    raise ValueError("Unusable inventory counted as delivery")
                flattened={"policy":name,"state":state,"flood_scenario":scenario,
                    "physical_inventory":budget,"usable_inventory":budget-lost,"trapped_inventory":lost,
                    **{field:row[field] for field in ("demand","delivered","coverage","gap","unreachable",
                        "reachable_grids","top10_supported_demand","top10_delivered","top10_coverage",
                        "top10_grids_positive_supported_demand","top10_grids_served","top10_grids_fully_served")}}
                scenarios.append(flattened)
                summaries[name].append(flattened)
            grid_rows.extend(dict(policy=name,state=state,**r) for r in by_grid)
    result={}
    for name,rows in summaries.items():
        worst=max(rows,key=lambda r:r["gap"])
        worst_high=min((r for r in rows if r["top10_coverage"] is not None),key=lambda r:r["top10_coverage"])
        result[name]=dict(initial_plan=policies[name].tolist(),
            worst_gap=worst["gap"],worst_coverage=min(r["coverage"] for r in rows),
            worst_gap_cases=[{"state":r["state"],"flood":r["flood_scenario"]} for r in rows
                             if abs(r["gap"]-worst["gap"])<.002],
            worst_top10_coverage=worst_high["top10_coverage"],
            worst_top10_cases=[{"state":r["state"],"flood":r["flood_scenario"]} for r in rows
                               if r["top10_coverage"] is not None
                               and abs(r["top10_coverage"]-worst_high["top10_coverage"])<2e-6],
            worst_top10_fully_served=min(r["top10_grids_fully_served"] for r in rows))
    out.mkdir(exist_ok=False,parents=True)
    files=(graph_path,settings,a4,water,grid,alternatives,cover,dem,reference)
    hashes={}
    for p in files:
        with p.open("rb") as f:
            hashes[str(p)]=hashlib.file_digest(f,"sha256").hexdigest()
    audit=dict(site_names=names,total_inventory=budget,
        reserve_physical_distribution={"west_ingress":75,"southeast_ingress":75},
        assumption="The 150-ration reserve is part of the existing 500. It remains at the two original entrances and does not move between sites after commitment.",
        early_change_in_planned_site_assignments=early_origin_release.tolist(),
        operating_rule={
            "before_stock_leaves_original_sites":"If the inbound and local delivery roads or receiving/storage conditions are not confirmed, keep the transfer stock at the original sites and activate the fallback allocation.",
            "only_count_success_after_handover":"Require stock receipt, usable storage and verified onward delivery paths. Loss of the original-to-temp replenishment path alone does not imply the prepositioned stock is trapped.",
            "after_handover_stock_inaccessible":"If the transferred stock cannot be safely released or sent to eligible local grids, count the actual inaccessible quantity separately and redispatch only reachable inventory. Do not restore the full original stock in the model."
        },
        supported_demand_only=True,policies=result,branches=contingency,input_sha256=hashes)
    (out/"summary.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    write_csv(out/"scenario_comparison.csv",scenarios)
    write_csv(out/"dispatch_by_grid.csv",grid_rows)
    print(json.dumps(result,indent=2))
    for row in scenarios:
        if row["flood_scenario"]=="broad":
            print(row["policy"],row["state"],round(row["gap"],2),round(row["top10_coverage"]*100,2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("graph_path","settings","a4","water","grid","alternatives","cover","dem","reference","out"):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
