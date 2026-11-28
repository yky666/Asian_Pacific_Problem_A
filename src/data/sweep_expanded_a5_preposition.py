"""Replay eastern prepositioning, pre-departure fallback and trapped stock."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from allocate_a5_scenarios import write_csv
from optimize_a5_robust_stock import CASES, optimize


AMOUNTS = tuple(range(0, 151, 25))
LOSS_PERCENT = (25, 50, 75, 100)
NETWORKS = ("wet_closure", "unknown_closed")
ACTIVE = ("west_ingress", "southeast_ingress", "north_ingress", "eastern_temporary")


def stages(amount):
    yield "success", 0, [0, 500-amount, 0, amount, 0]
    if amount:
        yield "fallback", 0, [0, 500, 0, 0, 0]
        for percent in LOSS_PERCENT:
            trapped = (amount*percent+99)//100
            yield "trapped", percent, [0, 500-amount, 0, amount-trapped, trapped]


def run(root, out):
    od_path = root/"runs/a5_expanded_plans_v1/od_costs.csv"
    report_path = root/"runs/a5_expanded_plans_v1/report.json"
    cfg_path = root/"configs/data/a5_hengzhou_planning_scenarios.json"
    report = json.loads(report_path.read_bytes())
    cfg = json.loads(cfg_path.read_bytes())
    assert cfg["main_supply_equivalents"] == 500
    with od_path.open(newline="",encoding="utf-8") as stream:
        od = list(csv.DictReader(stream))
    dispatch, per_scenario, summary = [], [], []
    for network in NETWORKS:
        data, costs = {}, {}
        for case in CASES:
            rows = [r for r in od if (r["network"],r["scenario"])==(network,case)]
            data[case] = {"units":rows,"demand":np.array([float(r["supported_demand"]) for r in rows]),
                          "top":np.array([r["a4_top10"]=="True" for r in rows])}
            active = [[float(r[site]) if r[site] else np.inf for r in rows] for site in ACTIVE]
            # The final stock account has no feasible transport arc.
            costs[case] = np.vstack((active,np.full(len(rows),np.inf)))
        cache = {}
        for amount in AMOUNTS:
            for state,percent,stock in stages(amount):
                assert sum(stock)==500
                key = tuple(stock)
                if key not in cache:
                    cache[key] = optimize(data,costs,np.array(stock),dict.fromkeys(CASES,0),cfg)
                result, assigned = cache[key]
                if any(row["used_stock_by_site"][-1] or row["delivered"] > 500-stock[-1]+1e-5
                       for row in result["scenarios"].values()):
                    raise ValueError("Trapped stock dispatched")
                label = {"network":network,"planned_east":amount,"state":state,"loss_pct":percent,
                         "stock_southeast":stock[1],"stock_east_releasable":stock[3],"stock_trapped":stock[4]}
                dispatch.extend({**label,**row} for row in assigned)
                for case in CASES:
                    row = result["scenarios"][case]
                    per_scenario.append({**label,"scenario":case,**{k:row[k] for k in
                        ("demand","delivered","coverage","gap","top10_coverage","top10_delivered",
                         "reachable_grids","top10_grids_fully_served")}})
                summary.append({**label,"worst_gap":result["worst_gap_rations"],
                                "worst_top10":result["worst_top10_coverage"],
                                "worst_gap_scenario":max(CASES,key=lambda case:result["scenarios"][case]["gap"])})
        for amount,original in ((0,"origins_rebalanced"),(150,"east_preposition")):
            ref = next(r for r in report["plans"] if (r["plan"],r["network"])==(original,network))
            match = [r for r in per_scenario if (r["network"],r["state"],r["planned_east"])==(network,"success",amount)]
            for row in match:
                for metric in ("delivered","gap","top10_coverage"):
                    np.testing.assert_allclose(row[metric],ref["scenarios"][row["scenario"]][metric],atol=1e-5,rtol=0)
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/"scenario_results.csv",per_scenario)
    write_csv(out/"worst_cases.csv",summary)
    write_csv(out/"dispatch_by_grid.csv",dispatch)
    digests = {}
    for path in (od_path,report_path,cfg_path):
        with path.open("rb") as stream:
            digests[path.relative_to(root).as_posix()] = file_digest(stream,"sha256").hexdigest()
    meta = {"inputs_sha256":digests,"total_stock":500,"planned_east_rations":list(AMOUNTS),
            "assumed_trapped_shares_pct":list(LOSS_PERCENT),"unknown_rule_threshold":cfg["unknown_edge_stress_share"],
            "scenario_rows":len(per_scenario),"inventory_state_rows":len(summary),"dispatch_rows":len(dispatch),
            "scope":"A trapped ration remains in physical inventory and cannot be dispatched. Remaining eastern stock retains its candidate's outgoing routes under the specified network rule."}
    (out/"summary.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(meta,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    run(**vars(parser.parse_args()))
