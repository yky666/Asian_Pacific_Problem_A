"""Compare risk-aware relief allocation on the buffered directed road graph."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from pyproj import Transformer
import rasterio
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, lil_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree


CASES=("strict","central","broad")
POLICIES=("mapped_no_disruption","reported_corridor_proxy","wet_slowdown","wet_closure","wet_and_unknown_closure")


def write_csv(path, rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def graph_records(graph):
    rows=graph["roads"]
    ids={node:i for i,node in enumerate(graph["nodes"])}
    lonlat=np.array(list(graph["nodes"].values()))
    fwd=Transformer.from_crs(4326,32649,always_xy=True)
    xy=np.column_stack(fwd.transform(*lonlat.T))
    forward=np.array([(ids[str(r["a"])],ids[str(r["b"])]) for r in rows])
    start,end=xy[forward[:,0]],xy[forward[:,1]]
    length=np.linalg.norm(end-start,axis=1)
    starts=np.r_[forward[:,0],forward[:,1]]
    ends=np.r_[forward[:,1],forward[:,0]]
    keep=np.r_[[r["forward"] for r in rows],[r["reverse"] for r in rows]]
    time=length*60/1000/np.array([r["speed_kmh"] for r in rows])
    return rows,lonlat,xy,fwd,forward,start,end,length,starts,ends,keep,time


def road_masks(start,end,length,mask,affine,frame):
    wet=np.zeros(len(start))
    unknown=np.zeros(len(start))
    height,width=mask.shape
    for i,(a,b,dist) in enumerate(zip(start,end,length,strict=True)):
        count=max(1,int(np.ceil(dist/10)))
        points=a+((np.arange(count)+.5)/count)[:,None]*(b-a)
        col,row=(~affine)*points.T
        row,col=np.floor(row).astype(int),np.floor(col).astype(int)
        inside=(row>=0)&(row<height)&(col>=0)&(col<width)
        coords=(row[inside],col[inside])
        values=mask[coords]
        wet[i]=np.count_nonzero(values==1)/count
        unknown[i]=np.count_nonzero((values==255)&frame[coords])/count
    return wet,unknown


def adjacency(n,starts,ends,keep,edge_time,blocked):
    times=np.r_[edge_time,edge_time]
    allowed=keep & ~np.r_[blocked,blocked] & (times>0)
    pairs={}
    for a,b,t in zip(starts[allowed],ends[allowed],times[allowed],strict=True):
        key=(a,b)
        pairs[key]=min(t,pairs.get(key,float("inf")))
    u,v=zip(*pairs)
    return csr_matrix((list(pairs.values()),(u,v)),shape=(n,n))


def solve(seconds, demands, priority, budgets, limit):
    # Minutes are additive road costs. The first LP serves as many units as
    # possible. The second spends that same service volume on priority and time.
    supplies,targets=np.where(seconds<=limit)
    served=np.zeros_like(demands,dtype=float)
    if not len(targets):
        return served, np.array([]), supplies, targets
    a=lil_matrix((len(budgets)+len(demands),len(targets)))
    a[supplies,np.arange(len(targets))]=1
    a[len(budgets)+targets,np.arange(len(targets))]=1
    bounds=np.r_[budgets,demands]
    first=linprog(-np.ones(len(targets)),A_ub=a.tocsr(),b_ub=bounds,method="highs")
    if not first.success:
        raise ValueError(first.message)
    transport=seconds[supplies,targets]/limit
    second=linprog(transport - 2*priority[targets],A_ub=a.tocsr(),b_ub=bounds,
                    A_eq=np.ones((1,len(targets))),b_eq=[float(first.x.sum())],method="highs")
    if not second.success:
        raise ValueError(second.message)
    v=second.x
    np.add.at(served,targets,v)
    if np.any(a@v > bounds+1e-6) or np.any(v< -1e-9):
        raise ValueError("Infeasible allocation")
    return served,v,supplies,targets


def nearest_greedy(costs, demand, budgets, limit):
    sources, targets = np.where(costs<=limit)
    remaining = budgets.copy()
    served = np.zeros_like(demand)
    allocation = np.zeros(len(targets))
    for i in np.argsort(costs[sources,targets],kind="stable"):
        a,b = sources[i],targets[i]
        value = min(remaining[a], demand[b]-served[b])
        remaining[a] -= value
        served[b] += value
        allocation[i] = value
    return served,allocation,sources,targets


def run(graph_path, settings_path, a4, water, grid, out):
    graph=json.loads(graph_path.read_bytes())
    config=json.loads(settings_path.read_bytes())
    rows,ll,xy,fwd,edges,start,end,length,starts,ends,keep,times=graph_records(graph)
    cfg=config["g80_reported_corridor_proxy_bbox"]
    lon,lat=ll[edges].mean(axis=1).T
    reported=np.array(["G80" in (r["ref"] or "") for r in rows]) & (
        (lon>=cfg[0])&(lon<=cfg[2])&(lat>=cfg[1])&(lat<=cfg[3]))
    if not reported.any():
        raise ValueError("Reported G80 corridor proxy did not match any OSM edge")
    local=np.array([not r["class_name"].startswith("motorway") for r in rows])
    local_nodes=np.unique(edges[local])
    tree=cKDTree(xy[local_nodes])
    specs=config["supply_road_access_candidates"]
    projected=np.column_stack(fwd.transform([s["lon"] for s in specs],[s["lat"] for s in specs]))
    supply_dist,supply_ix=tree.query(projected)
    if np.any(supply_dist>config["last_mile_snap_limit_m"]):
        raise ValueError("A modeled supply point failed its OSM snap distance check")
    supplies=local_nodes[supply_ix]
    if len(set(supplies))!=len(supplies):
        raise ValueError("Supply points collapsed onto the same OSM node")
    connector=config["assumed_connector_speed_kmh"]
    with a4.open(newline="",encoding="utf-8-sig") as f:
        a4_rows=list(csv.DictReader(f))
    with rasterio.open(grid) as src:
        frame=src.read(7)==1
    outcomes=[]; per_grid=[]; flows=[]; model_meta={}
    with rasterio.open(water) as src:
        affine=src.transform
        for case in CASES:
            raw=[r for r in a4_rows if r["scenario"]==case]
            used=[r for r in raw if float(r["exposed_population_on_supported_cells_est"] or 0)>0]
            if not used:
                raise ValueError(f"No supported demand for {case}")
            demand=np.array([float(r["exposed_population_on_supported_cells_est"])
                             * config["ration_per_exposed_person"] for r in used])
            priority=np.array([float(r["priority_score"] or 0) for r in used])
            wet=src.read(src.descriptions.index(f"{case}_consensus_new")+1)
            wp=np.argwhere(wet==1)
            px,py=affine*(wp[:,1]+.5,wp[:,0]+.5)
            unit_indices=np.column_stack((np.floor(px/1000),np.floor(py/1000))).astype(int)
            centers={}
            for unit in used:
                key=unit["unit_id"]
                pair=np.array(tuple(map(int,key.split("_")[-2:])))
                selected=(unit_indices==pair).all(axis=1)
                if not selected.any():
                    raise ValueError(f"No flooded location for {key}")
                centers[key]=(px[selected].mean(),py[selected].mean())
            last_dist,demand_ix=tree.query([centers[r["unit_id"]] for r in used])
            demand_nodes=local_nodes[demand_ix]
            hist,unknown=road_masks(start,end,length,wet,affine,frame)
            inferred_closure=(hist>=config["wet_edge_min_hit_share"]) & (
                             hist*length>=config["wet_edge_min_hit_length_m"])
            # Bridges are retained under purely inferred closures. The
            # independently reported corridor proxy can still affect a bridge.
            bridges=np.array([r["bridge"] not in (None,"no") for r in rows])
            inferred_closure &= ~bridges
            model_meta[case]={"positive_supported_demand_grids":len(used),"flood_grids_without_population_support":sum(
                float(r["flood_area_m2"])>0 and not r["exposed_population_on_supported_cells_est"] for r in raw),
                "unsnapped_supported_grids":int(np.count_nonzero(last_dist>config["last_mile_snap_limit_m"])),
                "wet_sampled_edges":int(np.count_nonzero(hist)),"wet_scenario_edge_closures":int(np.count_nonzero(inferred_closure))}
            for policy in POLICIES:
                blocked=np.zeros(len(rows),bool) if policy==POLICIES[0] else reported.copy()
                time=times.copy()
                if policy in POLICIES[2:]:
                    time*=1+2*hist+.5*unknown
                if policy in POLICIES[3:]:
                    blocked|=inferred_closure
                if policy==POLICIES[4]:
                    blocked|=(unknown>=config["unknown_edge_stress_share"]) & ~bridges
                costs=dijkstra(adjacency(len(xy),starts,ends,keep,time,blocked),directed=True,indices=supplies)[:,demand_nodes]
                costs=costs+supply_dist[:,None]*.06/connector+last_dist[None,:]*.06/connector
                costs[:,last_dist>config["last_mile_snap_limit_m"]]=np.inf
                reachable=(costs<=config["minutes_one_way_limit"]).any(axis=0)
                totals=[config["main_supply_equivalents"]]
                if policy in (POLICIES[0],POLICIES[3]):
                    totals.extend(config["supply_budget_sensitivity_equivalents"])
                experiments = [(policy,b,False) for b in totals]
                if policy=="wet_closure":
                    experiments.append(("wet_closure_nearest_greedy",config["main_supply_equivalents"],True))
                for name,budget,greedy in experiments:
                    budgets=np.array([s["share"]*budget for s in specs])
                    served,v,ss,tt=(nearest_greedy(costs,demand,budgets,config["minutes_one_way_limit"])
                        if greedy else solve(costs,demand,priority,budgets,config["minutes_one_way_limit"]))
                    outcome=dict(scenario=case,policy=name,total_supply=budget,
                         demand=float(demand.sum()),served=float(served.sum()),coverage_fraction=float(served.sum()/demand.sum()),
                         gap=float(np.maximum(demand-served,0).sum()),unreachable_demand=float(demand[~reachable].sum()),
                         reachable_but_unserved=float(np.maximum(demand[reachable]-served[reachable],0).sum()),
                         reachable_grids=int(reachable.sum()),demand_grids=len(demand),
                         grids_served_any=int((served>1e-8).sum()),
                         fully_served_grids=int((served>=demand-1e-7).sum()),
                         priority_weighted_service=float(priority@served),
                         total_ration_equivalent_minutes=float(v@costs[ss,tt]),
                         blocked_undirected_edge_segments=int(blocked.sum()))
                    if abs(outcome["gap"]-outcome["unreachable_demand"]-outcome["reachable_but_unserved"])>1e-6:
                        raise ValueError("Unserved demand does not reconcile")
                    outcomes.append(outcome)
                    if budget!=config["main_supply_equivalents"]:
                        continue
                    for j,r in enumerate(used):
                        per_grid.append(dict(scenario=case,policy=name,unit_id=r["unit_id"],
                            demand=demand[j],served=served[j],gap=max(0,demand[j]-served[j]),reachable=bool(reachable[j]),
                            connector_m=last_dist[j],best_minutes=float(costs[:,j].min()) if np.isfinite(costs[:,j]).any() else None))
                    for i,j,value in zip(ss,tt,v,strict=True):
                        if value>1e-8:
                            flows.append(dict(scenario=case,policy=name,supply=specs[i]["id"],
                                 unit_id=used[j]["unit_id"],travel_minutes=costs[i,j],allocated=value))
    out.mkdir(exist_ok=True,parents=True)
    for name,data in (("a5_comparison.csv",outcomes),("a5_grid_gaps.csv",per_grid),("a5_flows.csv",flows)):
        if data:
            write_csv(out/name,data)
    result={"model":model_meta,"nodes":len(xy),"road_segments":len(rows),"g80_proxy_segments":int(reported.sum()),
            "g80_proxy_osm_ways":sorted({r["way"] for r,selected in zip(rows,reported,strict=True) if selected}),
            "sources":[{**item,"modeled_snap_node":int(node),"connector_m":float(supply_dist[i]),
                        "snap_lonlat":ll[node].tolist()} for i,(item,node) in enumerate(zip(specs,supplies,strict=True))],
            "parameters":config,"outcomes":outcomes}
    (out/"a5_comparison.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    for row in outcomes:
        if row["total_supply"]==config["main_supply_equivalents"]:
            print(row["scenario"],row["policy"],round(row["coverage_fraction"]*100,2),
                  round(row["gap"],2),round(row["unreachable_demand"],2),row["reachable_grids"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("graph_path","settings_path","a4","water","grid","out"):
        p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
