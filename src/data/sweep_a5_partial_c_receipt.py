"""Test every integer releasable C stock under partial receipt and trapping."""
import argparse
from collections import defaultdict
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from allocate_a5_scenarios import CASES, write_csv
from optimize_a5_robust_stock import optimize
from sweep_a5_x474_c_stock import HUB_STATES, ROAD_STATES, prepare_stock_graphs


DOSES = (100, 125, 134, 150)
GAP_TOL = .01
COVER_TOL = 1e-5


def run(root, out):
    inputs, cfg, data, costs, *_ = prepare_stock_graphs(root)
    results, custody, thresholds = [], [], []
    cache = {}
    nominal = {}

    def solve(road, ab, cut, a, b, c):
        failed = (0, a, b)[HUB_STATES.index(ab)]
        stock = (a if ab!="A_cut" else 0, b if ab!="B_cut" else 0, c, 500-a-b-c+failed)
        assert sum(stock)==500 and min(stock)>=0 and (not cut or c==0)
        key = road, ab, cut, stock
        if key not in cache:
            result, grids = optimize(data,costs[road,ab,cut],np.array(stock),dict.fromkeys(CASES,0),cfg,temporary_capacity=500)
            delivered = defaultdict(float)
            for row in grids:
                assert 0 <= row["delivered"] <= row["supported_demand"]+1e-5
                delivered[row["scenario"]]+=row["delivered"]
            for case, row in result["scenarios"].items():
                assert row["delivered"] <= sum(stock[:3])+1e-5
                np.testing.assert_allclose(row["delivered"],delivered[case],atol=1e-6,rtol=0)
            cache[key]=result
        return cache[key]

    def record(label, run):
        for case,row in run["scenarios"].items():
            results.append(dict(**label,scenario=case,**{k:row[k] for k in
                ("delivered","gap","coverage","top10_coverage","top10_delivered","top10_grids_served")}))

    def qualifies(result, base):
        return (result["worst_gap_rations"] <= base["worst_gap_rations"]+GAP_TOL and
                all(result["scenarios"][k]["top10_coverage"] >=
                    base["scenarios"][k]["top10_coverage"]-COVER_TOL for k in CASES))

    for road in ROAD_STATES:
        for ab in HUB_STATES:
            base = solve(road,ab,False,250,250,0)
            nominal[road,ab] = base
            record(dict(x474=road,AB_state=ab,C_planned=0,C_releasable=0,mode="early_AB"),base)
            for dose in DOSES:
                a,b = (500-dose)//2, (501-dose)//2
                passed, gap_only, front_only = [], [], []
                for q in range(dose+1):
                    result = solve(road,ab,False,a,b,q)
                    record(dict(x474=road,AB_state=ab,C_planned=dose,C_releasable=q,mode="partial"),result)
                    if qualifies(result,base):
                        passed.append(q)
                    if result["worst_gap_rations"] <= base["worst_gap_rations"]+GAP_TOL:
                        gap_only.append(q)
                    if result["scenarios"]["central"]["top10_coverage"] > base["scenarios"]["central"]["top10_coverage"]+COVER_TOL:
                        front_only.append(q)
                cut = solve(road,ab,True,a,b,0)
                record(dict(x474=road,AB_state=ab,C_planned=dose,C_releasable=0,mode="C_outbound_cut"),cut)
                thresholds.append(dict(x474=road,AB_state=ab,C_planned=dose,
                    minimum_releasable_both=min(passed,default=None),
                    minimum_releasable_gap=min(gap_only,default=None),
                    minimum_to_improve_central_top10=min(front_only,default=None),
                    passing_quantities=" ".join(map(str,passed))))
                # Illustrative custody paths. Identical releasable stock on the same
                # open graph has identical results regardless of where undeliverable stock sits.
                for q in sorted({0,dose//4,dose//2,3*dose//4,dose} | set(passed[:1])):
                    remaining = dose-q
                    for trapped in sorted({0,remaining//2,remaining}):
                        scenario = solve(road,ab,False,a,b,q)
                        staging = remaining-trapped
                        assert a+b+q+trapped+staging==500
                        custody.append(dict(x474=road,AB_state=ab,C_planned=dose,C_releasable=q,
                            C_received=q+trapped,C_trapped=trapped,at_staging=staging,
                            worst_gap=scenario["worst_gap_rations"],min_top10=scenario["worst_top10_coverage"]))
        print(road, "completed", flush=True)

    robust=[]
    for dose in DOSES:
        for label,states in (("A_or_B_failure",("A_cut","B_cut")),("all_AB_states",HUB_STATES)):
            # The operating threshold must pass every constituent case, including both road states.
            selected = [r for r in thresholds if r["C_planned"]==dose and r["AB_state"] in states]
            common=set.intersection(*(set(map(int,r["passing_quantities"].split())) for r in selected))
            robust.append(dict(C_planned=dose,scope=label,
                minimum_releasable=min(common,default=None),passing_quantities=" ".join(map(str,sorted(common)))))
    out.mkdir(parents=True,exist_ok=False)
    for name,rows in (("scenario_results",results),("custody_examples",custody),("thresholds",thresholds),
                      ("robust_thresholds",robust)):
        write_csv(out/f"{name}.csv",rows)
    hashes={}
    for path in inputs:
        with path.open("rb") as stream:
            hashes[path.relative_to(root).as_posix()]=file_digest(stream,"sha256").hexdigest()
    report=dict(stock_total=500,doses=DOSES,input_sha256=hashes,solver_calls=len(cache),scenarios=len(results),
                custody_examples=len(custody),gap_tolerance=GAP_TOL,coverage_tolerance=COVER_TOL,
                robust_thresholds=robust)
    (out/"summary.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    run(**vars(parser.parse_args()))
