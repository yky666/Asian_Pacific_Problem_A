"""Compare pre-departure adaptive C stocking with fixed commitment and fallback."""
import argparse
import json
from hashlib import file_digest
from pathlib import Path

import numpy as np

from allocate_a5_scenarios import CASES, write_csv
from optimize_a5_robust_stock import optimize
from sweep_a5_x474_c_stock import HUB_STATES, ROAD_STATES, prepare_stock_graphs

CAPS = (0, 50, 60, 65, 66, 67, 68, 69, 70, 75, 85, 100, 125, 134)
LATE_LOSSES = (0, 1, 5, 10)


def run(root, out):
    inputs,cfg,data,costs,*_ = prepare_stock_graphs(root)
    rows,summary = [],[]
    for road in ROAD_STATES:
        for ab in HUB_STATES:
            solved={}
            for cap in CAPS:
                for loss in LATE_LOSSES:
                    for plan in ("fixed","adaptive","fallback"):
                        c={"fixed":134,"adaptive":cap,"fallback":0}[plan]
                        received=min(cap,c)
                        trapped=min(loss,received)
                        usable=received-trapped
                        a,b=(500-c)//2,(501-c)//2
                        failed={"AB_ready":0,"A_cut":a,"B_cut":b}[ab]
                        supply=(0 if ab=="A_cut" else a,0 if ab=="B_cut" else b,
                                usable,c-received+trapped+failed)
                        assert sum(supply)==500
                        if supply not in solved:
                            result,grids=optimize(data,costs[road,ab,False],np.array(supply),
                                                  dict.fromkeys(CASES,0),cfg,temporary_capacity=500)
                            for case,r in result["scenarios"].items():
                                assert r["delivered"]<=sum(supply[:3])+1e-5
                                np.testing.assert_allclose(r["delivered"],sum(g["delivered"] for g in grids
                                    if g["scenario"]==case),atol=1e-6,rtol=0)
                            solved[supply]=result
                        res=solved[supply]
                        label=dict(x474=road,AB_state=ab,verified_C_cap=cap,late_loss=loss,plan=plan,
                                   A_stock=a,B_stock=b,C_dispatched=c,C_received=received,C_usable=usable,
                                   C_trapped=trapped,staged=c-received,AB_trapped=failed)
                        summary.append(dict(**label,worst_gap=res["worst_gap_rations"],
                                            min_top10=res["worst_top10_coverage"]))
                        for case,r in res["scenarios"].items():
                            rows.append(dict(**label,scenario=case,**{k:r[k] for k in
                                             ("demand","delivered","gap","coverage","top10_coverage")}))
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/"scenario_results.csv",rows)
    write_csv(out/"worst_cases.csv",summary)
    hashes={}
    for p in inputs:
        with p.open("rb") as stream:
            hashes[p.relative_to(root).as_posix()]=file_digest(stream,"sha256").hexdigest()
    (out/"summary.json").write_text(json.dumps(dict(input_sha256=hashes,stock_total=500,capacity_levels=CAPS,
                           additional_trapping=LATE_LOSSES,scenario_rows=len(rows)),indent=2)+"\n",encoding="utf8")
    print(len(rows),"verified scenario rows")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    run(**vars(p.parse_args()))
