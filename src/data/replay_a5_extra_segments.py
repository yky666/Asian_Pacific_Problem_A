"""Test five versus seven restored segments under uneven and partial stock."""
import argparse
from collections import defaultdict
from hashlib import file_digest
import json
from pathlib import Path

from allocate_a5_scenarios import write_csv
from replay_a5_restoration_stock import run as replay

FIVE, SEVEN = "x474_plus_3", "x474_plus_6_3"
DOSES=(0,67,134)
SKEWS=(-100,-50,0,50,100)

def inventory():
    for q in DOSES:
        custody={(q,0,0)}
        if q:
            half=q//2
            custody|={(half,q-half,0),(half,0,q-half),(half,q-half-10,10),(0,0,q),(0,q,0)}
        for tilt in SKEWS:
            a=(500-q)//2+tilt
            for ready,staging,trapped in sorted(custody):
                assert a+(500-q-a)+ready+staging+trapped==500
                yield dict(C_preposition=q,A_placed=a,B_placed=500-q-a,C_releasable=ready,
                           C_staging=staging,C_trapped=trapped,policy=f"{q}_{tilt}_{ready}_{staging}_{trapped}")

def run(root,out):
    inputs,results,summary,dispatch=replay(root,out,inventory_factory=inventory,baseline_only=False)
    pairs=defaultdict(dict)
    for r in results:
        if r["plan"] in (FIVE,SEVEN):
            pairs[r["policy"],r["AB_state"],r["scenario"]][r["plan"]]=r
    delta=[]
    for pair in pairs.values():
        five,seven=(pair[p] for p in (FIVE,SEVEN))
        row={k:seven[k] for k in ("policy","AB_state","scenario","A_placed","B_placed","C_preposition",
                                  "C_releasable","C_staging","C_trapped","stranded")}
        for k in ("reachable_demand","delivered","top10_coverage","top10_delivered","gap"):
            row[k+"_five"]=five[k]
            row[k+"_seven"]=seven[k]
            row[k+"_delta"]=seven[k]-five[k]
        assert row["reachable_demand_delta"]>=-1e-6
        delta.append(row)
    gridpairs=defaultdict(dict)
    for r in dispatch:
        if r["plan"] in (FIVE,SEVEN):
            gridpairs[r["policy"],r["AB_state"],r["scenario"],r["unit_id"]][r["plan"]]=r
    grids=[]
    for p in gridpairs.values():
        before,after=p[FIVE],p[SEVEN]
        assert not before["reachable"] or after["reachable"]
        if not after["reachable"] or before["reachable"]:
            continue
        grids.append({**{k:after[k] for k in ("policy","AB_state","scenario","unit_id","a4_top10",
                      "supported_demand","delivered","A_placed","B_placed","C_preposition","C_releasable","C_staging","C_trapped")}})
    grouped=defaultdict(float)
    for r in grids: grouped[r["policy"],r["AB_state"],r["scenario"]]+=r["supported_demand"]
    for r in delta:
        assert abs(grouped[r["policy"],r["AB_state"],r["scenario"]]-r["reachable_demand_delta"])<1e-6
    out.mkdir(parents=True,exist_ok=False)
    for name,rows in (("scenario_results",results),("worst_cases",summary),("five_seven",delta),("new_grids",grids)):
        write_csv(out/f"{name}.csv",rows)
    hashes={}
    for p in inputs:
        with p.open("rb") as f: hashes[p.relative_to(root).as_posix()]=file_digest(f,"sha256").hexdigest()
    report=dict(rows=len(results),paired_rows=len(delta),grid_rows=len(grids),input_sha256=hashes,
                C_doses=DOSES,AB_tilts=SKEWS)
    (out/"summary.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(report)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    run(**vars(p.parse_args()))
