"""Audit feasible ration guarantees and displaced deliveries for grid 331_2533."""
import argparse
from collections import defaultdict
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import rasterio

from allocate_a5_scenarios import CASES, write_csv
from optimize_a5_robust_stock import optimize
from replay_a5_extra_segments import FIVE, SEVEN, inventory
from replay_a5_restoration_stock import run as replay

GRID="utm49_1000_331_2533"
LEVELS=("25","50","75","full")


def run(root,out):
    model_rows, shifts, checks = [], [], []

    def evaluation(plan,state,stock_label,data,costs,stock,cfg):
        if plan not in (FIVE,SEVEN):
            return
        idx={k:next(i for i,r in enumerate(data[k]["units"]) if r["unit_id"]==GRID) for k in CASES}
        cap={k:min(float(data[k]["demand"][idx[k]]),float(stock[costs[k][:,idx[k]]<=cfg["minutes_one_way_limit"]].sum()))
             for k in CASES}
        call=lambda levels:optimize(data,costs,stock,dict.fromkeys(CASES,0),cfg,temporary_capacity=500,grid_floors=levels)
        base,base_rows=call(None)
        baseline={(r["scenario"],r["unit_id"]):r["delivered"] for r in base_rows}
        memo={}
        for level in LEVELS:
            requested={k:float(data[k]["demand"][idx[k]]) if level=="full" else float(level) for k in CASES}
            applied=tuple(min(requested[k],cap[k]) for k in CASES)
            # Solve the feasible relaxation and explicitly record any unmet request.
            if applied not in memo:
                if all(baseline[k,GRID]+1e-7>=f for k,f in zip(CASES,applied)):
                    memo[applied] = base,base_rows
                else:
                    levels={k:np.zeros(len(data[k]["units"])) for k in CASES}
                    for k,f in zip(CASES,applied):
                        levels[k][idx[k]]=f
                    memo[applied]=call(levels)
            result,rows=memo[applied]
            bycase=defaultdict(list)
            for r in rows:
                bycase[r["scenario"]].append(r)
            label=dict(plan=plan,AB_state=state,level=level,**stock_label)
            for k,f in zip(CASES,applied):
                actual=next(r["delivered"] for r in bycase[k] if r["unit_id"]==GRID)
                assert actual>=f-1e-5
                row=result["scenarios"][k]
                displaced=0.
                for r in bycase[k]:
                    diff=r["delivered"]-baseline[k,r["unit_id"]]
                    if r["unit_id"]!=GRID and diff<-.005:
                        displaced-=diff
                        shifts.append(dict(**label,scenario=k,unit_id=r["unit_id"],top10=r["a4_top10"],
                                     before=baseline[k,r["unit_id"]],after=r["delivered"],change=diff))
                assert row["delivered"]<=stock[:3].sum()+1e-5
                model_rows.append(dict(**label,scenario=k,rank=data[k]["units"][idx[k]]["priority_rank"],
                    demand=float(data[k]["demand"][idx[k]]),requested=requested[k],attainable_cap=cap[k],
                    feasible=requested[k]<=cap[k]+1e-6,applied_floor=f,target_delivered=actual,
                    target_baseline=baseline[k,GRID],other_reduced=displaced,delivered=row["delivered"],
                    gap=row["gap"],top10_coverage=row["top10_coverage"],worst_gap=result["worst_gap_rations"],
                    worst_gap_delta=result["worst_gap_rations"]-base["worst_gap_rations"]))
        if plan==SEVEN and state=="A_cut" and stock_label["policy"]=="67_0_33_24_10":
            path=root/"runs/a3_hengzhou_expanded_v1/expanded_masks.tif"
            graph=json.loads((root/"runs/a4_a5_hengzhou_scenarios_v1/osm_buffered_graph.json").read_bytes())
            ll=np.array(list(graph["nodes"].values()))
            from pyproj import Transformer
            project=Transformer.from_crs(4326,32649,always_xy=True)
            with rasterio.open(path) as ds:
                for k in CASES:
                    m=data[k];i=idx[k]; node=int(m["snaps"][i])
                    start=np.array(project.transform(*ll[node]))
                    count=max(2,int(np.ceil(m["connector"][i]/5))+1)
                    samples=np.linspace(start,m["centers"][i],count)
                    cc,rr=np.floor((~ds.transform)*samples.T).astype(int)
                    wet=ds.read(ds.descriptions.index(k+"_new")+1)[rr,cc]
                    old=ds.read(ds.descriptions.index(k+"_w0")+1)[rr,cc]
                    checks.append(dict(scenario=k,node=list(graph["nodes"])[node],
                        lon=float(ll[node,0]),lat=float(ll[node,1]),length_m=float(m["connector"][i]),
                        sampled_points=count,new_wet_samples=int((wet==1).sum()),old_water_samples=int((old==1).sum()),
                        unknown_samples=int((wet==255).sum()),field_status="unverified",
                        alternate_handoff_replay="not_assumed"))

    def stock_suite():
        # Compare balanced receipt/custody states and both 50-ration asymmetries.
        for r in inventory():
            shift=int(r["policy"].split("_")[1])
            if abs(shift)<=50:
                yield r
    inputs,*_=replay(root,out,inventory_factory=stock_suite,baseline_only=False,evaluate=evaluation)
    out.mkdir(parents=True,exist_ok=False)
    for name,rows in (("outcomes",model_rows),("reduced_grids",shifts),("connector_audit",checks)):
        write_csv(out/f"{name}.csv",rows)
    hashes={}
    for p in inputs:
        with p.open("rb") as f: hashes[p.relative_to(root).as_posix()]=file_digest(f,"sha256").hexdigest()
    summary=dict(grid=GRID,rows=len(model_rows),reduced_grid_rows=len(shifts),cases=list(CASES),levels=LEVELS,
                 input_sha256=hashes,policy="Hard floors when feasible; otherwise clipped to grid demand and reachable stock.")
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    print(summary)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    run(**vars(p.parse_args()))
