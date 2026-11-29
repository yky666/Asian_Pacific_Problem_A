"""Replay conditional segment restoration with frozen A/B stock and flood inputs."""
import argparse
import csv
from hashlib import file_digest
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from allocate_a5_scenarios import CASES, adjacency, write_csv
from optimize_a5_robust_stock import optimize
from screen_a5_backup_hubs import prepare_replay, route_minutes
from sweep_a5_x474_c_stock import HUB_STATES, SEGMENT_NODES, SEGMENT_WAY


def run(root, out):
    paths, cfg, data, _, graph, _ = prepare_replay(root)
    runs = root/"runs"
    sites_path = runs/"a5_expanded_backup_hubs_v1/report.json"
    repair_path = runs/"a5_expanded_third_backup_v3/repair_only_segments.csv"
    ids, edges, roads = (graph[k] for k in ("ids","edges","roads"))
    sites = json.loads(sites_path.read_bytes())["sites"]
    hubs = [ids.index(r["osm_node"]) for r in sites if r["site"] in ("backup_a","backup_b")]
    keyed = {(int(r["way"]), *sorted((ids[u],ids[v]))):i
             for i, (r,(u,v)) in enumerate(zip(roads,edges,strict=True))}
    x474 = keyed[(SEGMENT_WAY,*sorted(SEGMENT_NODES))]
    sets = {"1":set(), "5":set(), "6":set(), "3":set()}
    with repair_path.open(newline="",encoding="utf8") as f:
        for r in csv.DictReader(f):
            if r["rank"] in sets:
                sets[r["rank"]].add(keyed[(int(r["osm_way"]),*sorted((r["node_from"],r["node_to"])))])
    assert sets["5"] == {x474}
    plans = {"closed":set(), "x474":{x474}}
    for n in (1,2,3):
        for ranks in combinations(("1","6","3"),n):
            plans["x474_plus_"+"_".join(ranks)] = set.union({x474},*(sets[r] for r in ranks))

    rows, grids, summaries, segment_rows, features = [], [], [], [], []
    for plan, restore in plans.items():
        for i in sorted(restore):
            edge = roads[i]
            u,v = edges[i]
            props=dict(plan=plan,osm_way=edge["way"],road=edge["ref"] or edge["name"] or "",
                       node_a=ids[u],node_b=ids[v],status="conditional_only",
                       **{k+"_closure":"+".join(name for name,m in graph["closure_reasons"][k].items() if m[i])
                          for k in CASES})
            segment_rows.append(props)
            features.append(dict(type="Feature",properties=props,
                                 geometry=dict(type="LineString",coordinates=graph["ll"][[u,v]].tolist())))
        for state in HUB_STATES:
            cut = [] if state=="AB_ready" else [0 if state=="A_cut" else 1]
            stocks = np.array([0 if 0 in cut else 250,0 if 1 in cut else 250,250*len(cut)])
            assert stocks.sum()==500
            mandatory = graph["failed_edges"] | np.isin(edges,[hubs[i] for i in cut]).any(axis=1)
            costs, counts = {}, {}
            for case in CASES:
                weights,blocked=graph["road_states"][case]
                blocked = blocked.copy()
                blocked[x474] = True
                active = sorted(restore - set(np.flatnonzero(mandatory)))
                counts[case] = int(blocked[active].sum())
                blocked[active] = False
                blocked |= mandatory
                g=adjacency(len(graph["ids"]),graph["starts"],graph["ends"],graph["keep"],weights,blocked)
                od=route_minutes(g,hubs,data[case],cfg["minutes_one_way_limit"],
                                 cfg["last_mile_snap_limit_m"],.06/cfg["assumed_connector_speed_kmh"])
                od[cut]=np.inf
                costs[case]=np.vstack((od,np.full(od.shape[1],np.inf)))
            result,dispatch=optimize(data,costs,stocks,dict.fromkeys(CASES,0),cfg)
            for case,r in result["scenarios"].items():
                d=data[case]["demand"]
                reach=((costs[case][:2]<=cfg["minutes_one_way_limit"]) & (stocks[:2,None]>0)).any(axis=0)
                selected=data[case]["top"]
                rows.append(dict(plan=plan,AB_state=state,scenario=case,selected_segments=len(restore),
                                 reopened_segments=counts[case],reachable_demand=float(d[reach].sum()),
                                 reachable_top10_demand=float(d[reach&selected].sum()),
                                 **{key:r[key] for key in ("demand","delivered","gap","top10_coverage")}))
                assert r["delivered"]<=stocks[:2].sum()+1e-5
            grids.extend(dict(plan=plan,AB_state=state,**r) for r in dispatch)
            summaries.append(dict(plan=plan,AB_state=state,selected_segments=len(restore),
                                  worst_gap=result["worst_gap_rations"],min_top10=result["worst_top10_coverage"]))
    base={(r["AB_state"],r["scenario"]):r for r in rows if r["plan"]=="closed"}
    for r in rows:
        ref=base[r["AB_state"],r["scenario"]]
        for field in ("reachable_demand","reachable_top10_demand","delivered","top10_coverage"):
            r["delta_"+field]=r[field]-ref[field]
        assert r["delta_reachable_demand"]>=-1e-7
        assert abs(sum(t["delivered"] for t in grids if (t["plan"],t["AB_state"],t["scenario"])==
                       (r["plan"],r["AB_state"],r["scenario"]))-r["delivered"])<=1e-5
    out.mkdir(parents=True,exist_ok=False)
    for name,records in (("scenario_results",rows),("worst_cases",summaries),
                         ("segments",segment_rows),("dispatch_by_grid",grids)):
        write_csv(out/f"{name}.csv",records)
    (out/"segments.geojson").write_text(json.dumps(dict(type="FeatureCollection",features=features))+"\n",encoding="utf8")
    hashes={}
    for path in (*paths,sites_path,repair_path):
        with path.open("rb") as f:
            hashes[path.relative_to(root).as_posix()]=file_digest(f,"sha256").hexdigest()
    (out/"summary.json").write_text(json.dumps(dict(input_sha256=hashes,physical_stock=500,
        original_stock=[250,250],cases=len(rows),plans=list(plans)),indent=2)+"\n",encoding="utf8")
    print(len(rows),"restoration outcomes verified")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    run(**vars(p.parse_args()))
