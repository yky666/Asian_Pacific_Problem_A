"""Cross archived conditional road sets with fixed and capacity-based stocks."""
import argparse
import csv
import json
from pathlib import Path
from hashlib import file_digest
import numpy as np
from allocate_a5_scenarios import CASES, adjacency, write_csv
from optimize_a5_robust_stock import optimize
from screen_a5_backup_hubs import prepare_replay, route_minutes
from sweep_a5_x474_c_stock import HUB_STATES, SEGMENT_WAY, SEGMENT_NODES

PLANS=("closed","x474","x474_plus_3","x474_plus_6_3")
DOSES=(0,66,67,68,125,134)

def inventory_cases():
    for q in DOSES:
        yield dict(C_preposition=q,A_placed=(500-q)//2,B_placed=(501-q)//2,
                   C_releasable=q,C_staging=0,C_trapped=0,policy="balanced")


def run(root,out,*,inventory_factory=inventory_cases,baseline_only=True, evaluate=None, adjust_costs=None, extra_block=None, plans=PLANS):
    inputs,cfg,data,_,graph,_=prepare_replay(root)
    run=root/"runs"
    pair=run/"a5_expanded_backup_hubs_v1/report.json"
    third=run/"a5_expanded_third_backup_v3/summary.json"
    segments=run/"a5_road_restoration_v1/segments.csv"
    previous=run/"a5_road_restoration_v1/scenario_results.csv"
    ids,edges=graph["ids"],graph["edges"]
    hubs=[ids.index(r["osm_node"]) for r in json.loads(pair.read_bytes())["sites"]
          if r["site"] in ("backup_a","backup_b")]
    hubs.append(ids.index(json.loads(third.read_bytes())["c_osm_node"]))
    key={(str(r["way"]),*sorted((ids[u],ids[v]))):i
         for i,(r,(u,v)) in enumerate(zip(graph["roads"],edges,strict=True))}
    x474=key[(str(SEGMENT_WAY),*sorted(SEGMENT_NODES))]
    restore={p:[] for p in PLANS}
    with segments.open(newline="",encoding="utf8") as f:
        for r in csv.DictReader(f):
            if r["plan"] in restore:
                restore[r["plan"]].append(key[(r["osm_way"],*sorted((r["node_a"],r["node_b"])))])
    assert [len(v) for v in restore.values()]==[0,1,5,7]
    with previous.open(newline="",encoding="utf8") as f:
        old={(r["plan"],r["AB_state"],r["scenario"]):r for r in csv.DictReader(f)}
    results,summaries,dispatch=[],[],[]
    for plan in plans:
        selected=restore[plan]
        if extra_block is not None and evaluate is None:
            raise ValueError("Extra road closures require a scenario evaluator")
        for state in HUB_STATES:
            failed={"AB_ready":None,"A_cut":0,"B_cut":1}[state]
            forced=graph["failed_edges"].copy()
            if extra_block is not None:
                forced|=extra_block(graph)
            if failed is not None:
                forced|=(edges==hubs[failed]).any(axis=1)
            costs={}
            for case in CASES:
                weights,blocked=graph["road_states"][case]
                blocked=blocked.copy()
                blocked[x474]=True
                blocked[selected]=False
                blocked|=forced
                g=adjacency(len(ids),graph["starts"],graph["ends"],graph["keep"],weights,blocked)
                od=route_minutes(g,hubs,data[case],cfg["minutes_one_way_limit"],
                                 cfg["last_mile_snap_limit_m"],.06/cfg["assumed_connector_speed_kmh"])
                if adjust_costs is not None:
                    adjust_costs(plan,state,case,g,od,graph,hubs,data[case],cfg,weights,blocked)
                if failed is not None:
                    od[failed]=np.inf
                costs[case]=np.vstack((od,np.full(od.shape[1],np.inf)))
            for inventory in inventory_factory():
                a,b,q=(inventory[k] for k in ("A_placed","B_placed","C_preposition"))
                stock=[a,b,inventory["C_releasable"],inventory["C_staging"]+inventory["C_trapped"]]
                if failed is not None:
                    stock[3],stock[failed]=stock[3]+stock[failed],0
                assert sum(stock)==500
                if evaluate is not None:
                    evaluate(plan,state,inventory,data,costs,np.array(stock),cfg)
                    continue
                ans,grids=optimize(data,costs,np.array(stock),dict.fromkeys(CASES,0),cfg,temporary_capacity=500)
                label=dict(plan=plan,AB_state=state,C_preposition=q,A_placed=a,B_placed=b,stranded=stock[3])
                if not baseline_only:
                    label.update(inventory)
                summaries.append(dict(**label,worst_gap=ans["worst_gap_rations"],min_top10=ans["worst_top10_coverage"]))
                dispatch.extend(dict(**label,**row) for row in grids)
                for case,r in ans["scenarios"].items():
                    demand=data[case]["demand"]
                    reach=((costs[case][:3]<=cfg["minutes_one_way_limit"]) & (np.array(stock[:3])[:,None]>0)).any(axis=0)
                    assert r["delivered"]<=sum(stock[:3])+1e-5
                    np.testing.assert_allclose(r["delivered"],sum(t["delivered"] for t in grids if t["scenario"]==case),atol=1e-6)
                    if q==0 and a==b==250:
                        for k in ("delivered","gap","top10_coverage"):
                            np.testing.assert_allclose(r[k],float(old[plan,state,case][k]),atol=1e-6)
                    results.append(dict(**label,scenario=case,reachable_demand=float(demand[reach].sum()),
                        **{k:r[k] for k in ("demand","delivered","gap","top10_coverage","top10_delivered")}))
    if not baseline_only:
        return (*inputs,pair,third,segments,previous), results,summaries,dispatch
    lookup={(r["plan"],r["AB_state"],r["C_preposition"],r["scenario"]):r for r in results}
    for r in results:
        ref=lookup["closed",r["AB_state"],r["C_preposition"],r["scenario"]]
        ab=lookup[r["plan"],r["AB_state"],0,r["scenario"]]
        for col in ("reachable_demand","delivered","top10_coverage"):
            r["road_delta_"+col]=r[col]-ref[col]
            r["stock_delta_"+col]=r[col]-ab[col]
        assert r["road_delta_reachable_demand"]>=-1e-7
    out.mkdir(parents=True,exist_ok=False)
    for name,rows in (("scenario_results",results),("worst_cases",summaries),("dispatch_by_grid",dispatch)):
        write_csv(out/f"{name}.csv",rows)
    hashes={}
    for p in (*inputs,pair,third,segments,previous):
        with p.open("rb") as f: hashes[p.relative_to(root).as_posix()]=file_digest(f,"sha256").hexdigest()
    (out/"summary.json").write_text(json.dumps(dict(input_sha256=hashes,stock=500,rows=len(results),doses=DOSES,
        assumption="C receives and can dispatch the entire verified batch before road disruption."),indent=2)+"\n",encoding="utf8")
    print(len(results),"road-stock outcomes verified")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    run(**vars(p.parse_args()))
