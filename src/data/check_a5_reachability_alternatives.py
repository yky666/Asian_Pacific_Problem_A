"""Decompose wet-closure reachability and test fixed-stock emergency logistics options."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
import rasterio
from scipy.ndimage import distance_transform_edt
from scipy.optimize import linprog
from scipy.sparse import lil_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from allocate_a5_scenarios import CASES, adjacency, graph_records, road_masks, solve, write_csv


def targets(rows, wet, affine, local_nodes, tree, *, include_centers=False):
    used = [r for r in rows if float(r["exposed_population_on_supported_cells_est"] or 0)>0]
    rr, cc = np.nonzero(wet==1)
    x, y = affine*(cc+.5,rr+.5)
    points=np.column_stack((x,y))
    bins=np.floor(points/1000).astype(int)
    centers=[]
    for row in used:
        key=tuple(map(int,row["unit_id"].split("_")[-2:]))
        cell=points[(bins==key).all(axis=1)]
        if not len(cell):
            raise ValueError(f"No wet model cell for {row['unit_id']}")
        centers.append(cell.mean(axis=0))
    distance, position=tree.query(centers)
    result = (used,np.array([float(r["exposed_population_on_supported_cells_est"]) for r in used]),
            np.array([float(r["priority_score"] or 0) for r in used]),local_nodes[position],distance)
    return (*result, np.array(centers)) if include_centers else result


def retained_paths(nominal_predecessors, actual, supply, targets):
    """Time the nominal shortest route in the damaged graph, without replanning."""
    costs=np.full((len(supply),len(targets)),np.inf)
    for i,root in enumerate(supply):
        for j,target in enumerate(targets):
            current=int(target)
            time=0.
            while current != root:
                previous=int(nominal_predecessors[i,current])
                if previous<0:
                    break
                step=actual[previous,current]
                if step<=0:
                    break
                time+=float(step)
                current=previous
            if current==root:
                costs[i,j]=time
    return costs


def route_feature(source,target,previous,ll,properties):
    stop=int(target)
    nodes=[stop]
    while stop!=source:
        stop=int(previous[stop])
        if stop<0:
            raise ValueError(f"Selected example has no road path: {properties}")
        nodes.append(stop)
    if len(nodes)<2:
        return None
    return {"type":"Feature","properties":properties,
            "geometry":{"type":"LineString","coordinates":ll[nodes[::-1]].tolist()}}


def classify(case, data, nominal, wet, limit, snap_limit):
    summary=defaultdict(float)
    counts=defaultdict(int)
    audits=[]
    for i,row in enumerate(data["units"]):
        value=float(data["demand"][i])
        snap_failure=bool(data["connector"][i]>snap_limit)
        ref_disconnected=not bool(np.isfinite(nominal[i]))
        wet_disconnected=not bool(np.isfinite(wet[i]))
        added_disconnection=wet_disconnected and not ref_disconnected
        over_limit=not wet_disconnected and bool(wet[i]>limit)
        if snap_failure:
            reason="last_mile_over_800m"
        elif ref_disconnected:
            reason="no_directed_path_even_without_closure"
        elif added_disconnection:
            reason="disconnect_after_assumed_closures"
        elif over_limit:
            reason="finite_route_over_45_minutes"
        else:
            reason="reachable_within_original_limits"
        counts[reason]+=1
        summary[reason]+=value
        audits.append(dict(scenario=case,unit_id=row["unit_id"],demand=value,exclusive_reason=reason,
            connector_m=float(data["connector"][i]),nominal_travel_min=float(nominal[i]) if np.isfinite(nominal[i]) else None,
            affected_travel_min=float(wet[i]) if np.isfinite(wet[i]) else None,
            fails_snap=snap_failure,disconnected_by_closure=added_disconnection,
            exceeds_time_if_connected=over_limit,
            detour_past_limit=over_limit and bool(nominal[i]<=limit)))
    keys=("last_mile_over_800m","no_directed_path_even_without_closure",
          "disconnect_after_assumed_closures","finite_route_over_45_minutes","reachable_within_original_limits")
    overlaps={}
    for key in ("fails_snap","disconnected_by_closure","exceeds_time_if_connected","detour_past_limit"):
        flagged=[r for r in audits if r[key]]
        overlaps[key]={"rations":sum(r["demand"] for r in flagged),"grids":len(flagged)}
    for key in ("disconnected_by_closure","exceeds_time_if_connected"):
        flagged=[r for r in audits if r["fails_snap"] and r[key]]
        overlaps[f"fails_snap_and_{key}"]={"rations":sum(r["demand"] for r in flagged),"grids":len(flagged)}
    return {k:{"rations":summary[k],"grids":counts[k]} for k in keys},overlaps,audits


def scenario_metrics(scenario,name,data,cost,stocks,limit):
    demand,priority=data["demand"],data["priority"]
    served,amount,si,ui=solve(cost,demand,priority,stocks,limit)
    reachable=(cost<=limit).any(axis=0)
    total=demand.sum()
    unavailable=demand[~reachable].sum()
    shortfall=np.maximum(demand-served,0).sum()
    supply_by_site=np.bincount(si,amount,minlength=len(stocks))
    if abs(shortfall-(total-served.sum()))>1e-6 or np.any(supply_by_site>stocks+1e-6):
        raise ValueError(f"Supply or demand reconciliation failed: {scenario} {name}")
    summary=dict(scenario=scenario,policy=name,minutes_limit=limit,inventory=float(stocks.sum()),
        demand=float(total),served=float(served.sum()),coverage_fraction=float(served.sum()/total),
        total_gap=float(shortfall),unreachable_gap=float(unavailable),
        reachable_but_unserved=float(shortfall-unavailable),reachable_grids=int(reachable.sum()),
        stock_used_by_site=supply_by_site.tolist())
    records=[dict(scenario=scenario,policy=name,unit_id=r["unit_id"],
                  demand=float(demand[i]),served=float(served[i]),reachable=bool(reachable[i]),
                  min_minutes=float(best) if np.isfinite(best:=cost[:,i].min()) else None)
             for i,r in enumerate(data["units"])]
    return summary,records


def choose_sites(pool, data, limit, ll):
    """Rank a fixed dry-road screen by newly reachable modeled demand, across scenarios."""
    deficits={k:~(d["detour"]<=limit).any(axis=0) for k,d in data.items()}
    rankings=[]
    chosen=[]
    for _ in range(2):
        scores=np.zeros(len(pool))
        broad=np.zeros(len(pool))
        for key,d in data.items():
            gain=(d["temp_cost"]<=limit) @ (d["demand"]*deficits[key])
            scores+=gain/d["demand"].sum()
            if key=="broad":
                broad=gain
        allowed=np.ones(len(pool),bool)
        if chosen:
            allowed &= np.linalg.norm((ll[pool]-ll[pool[chosen[0]]])*[102500,110800],axis=1)>=600
        best=max(np.flatnonzero(allowed),key=lambda j:(scores[j],broad[j],-int(pool[j])))
        if scores[best]<=0:
            break
        rankings.append({"newly_reachable_model_demand_before_capacity": {
            key:float((d["demand"]*deficits[key])[d["temp_cost"][best]<=limit].sum()) for key,d in data.items()
        },"normalized_gain_sum":float(scores[best])})
        chosen.append(best)
        for key,d in data.items():
            deficits[key] &= d["temp_cost"][best]>limit
    return chosen,rankings


def common_stock_policy(cases,costs,original_stock,limit,reserve):
    """Optimize a single inventory split, before demand and routes are revealed."""
    n=len(costs["strict"])
    arcs={k:np.where(d<=limit) for k,d in costs.items()}
    variables=n+sum(len(t) for _,t in arcs.values())
    inequalities=sum(len(d["demand"])+n+1 for d in cases.values())+1
    a=lil_matrix((inequalities,variables))
    bound=np.zeros(inequalities)
    objective=np.zeros(variables)
    lo,next_row=n,0
    for scenario,data in cases.items():
        supply,target=arcs[scenario]
        size=len(data["demand"])
        cols=np.arange(lo,lo+len(target))
        lo+=len(target)
        a[next_row+np.arange(n),np.arange(n)]=-1
        a[next_row+supply,cols]=1
        next_row+=n
        a[next_row+target,cols]=1
        bound[next_row:next_row+size]=data["demand"]
        next_row+=size
        reference,*_=solve(data["detour"],data["demand"],data["priority"],original_stock,limit)
        a[next_row,cols]=-1
        bound[next_row]=-max(0,reference.sum()-1e-7)
        next_row+=1
        objective[cols]=-1/(len(cases)*data["demand"].sum())
    a[-1,len(original_stock):n]=1
    bound[-1]=reserve
    equality=np.zeros((1,variables))
    equality[0,:n]=1
    fit=linprog(objective,A_ub=a.tocsr(),b_ub=bound,A_eq=equality,
                b_eq=[original_stock.sum()],method="highs")
    if not fit.success:
        raise ValueError(f"Joint stock split failed: {fit.message}")
    return fit.x[:n]


def run(graph_path, settings, a4, water, grid, earlier, out):
    graph=json.loads(graph_path.read_bytes())
    cfg=json.loads(settings.read_bytes())
    recorded=json.loads(earlier.read_bytes())
    rows,ll,xy,fwd,edges,start,end,length,starts,ends,keep,times=graph_records(graph)
    specs=cfg["supply_road_access_candidates"]
    local=np.array([not r["class_name"].startswith("motorway") for r in rows])
    bridges=np.array([r["bridge"] not in (None,"no") for r in rows])
    local_nodes=np.unique(edges[local])
    tree=cKDTree(xy[local_nodes])
    reference_points=np.column_stack(fwd.transform([s["lon"] for s in specs],[s["lat"] for s in specs]))
    supply_dist,positions=tree.query(reference_points)
    supply=local_nodes[positions]
    lon,lat=ll[edges].mean(axis=1).T
    left,bottom,right,top=cfg["g80_reported_corridor_proxy_bbox"]
    reported=np.array(["G80" in (r["ref"] or "") for r in rows]) & (
        (lon>=left)&(lon<=right)&(lat>=bottom)&(lat<=top))
    nominal_graph=adjacency(len(xy),starts,ends,keep,times,np.zeros(len(rows),bool))
    nominal_paths,predecessors=dijkstra(nominal_graph,directed=True,indices=supply,return_predecessors=True)
    with rasterio.open(grid) as ds:
        frame=ds.read(7)==1
        profile=ds.profile
    with a4.open(newline="",encoding="utf-8") as f:
        a4_rows=list(csv.DictReader(f))
    cases={}
    sep=[]
    cause_result={}
    time_limit=cfg["minutes_one_way_limit"]
    snap_limit=cfg["last_mile_snap_limit_m"]
    speed=cfg["assumed_connector_speed_kmh"]
    budget=cfg["main_supply_equivalents"]
    original_stock=np.array([s["share"]*budget for s in specs])
    with rasterio.open(water) as src:
        if (src.shape,src.transform,src.crs)!=(frame.shape,profile["transform"],profile["crs"]):
            raise ValueError("A3 geometry mismatch")
        for key in CASES:
            wet=src.read(src.descriptions.index(f"{key}_consensus_new")+1)
            units,pop,priority,snaps,connector=targets(
                [r for r in a4_rows if r["scenario"]==key],wet,src.transform,local_nodes,tree)
            data=dict(units=units,demand=pop*cfg["ration_per_exposed_person"],priority=priority,
                      connector=connector,snaps=snaps)
            hist,unknown=road_masks(start,end,length,wet,src.transform,frame)
            blocked=reported | ((hist>=cfg["wet_edge_min_hit_share"]) &
                    (hist*length>=cfg["wet_edge_min_hit_length_m"]) & ~bridges)
            actual=adjacency(len(xy),starts,ends,keep,times*(1+2*hist+.5*unknown),blocked)
            link=(supply_dist[:,None]+connector[None,:])*.06/speed
            before=(nominal_paths[:,snaps]+link).min(axis=0)
            after=dijkstra(actual,directed=True,indices=supply)[:,snaps]+link
            exclusive,overlap,audits=classify(key,data,before,after.min(axis=0),time_limit,snap_limit)
            sep.extend(audits)
            cause_result[key]={"exclusive":exclusive,"overlapping_flags":overlap}
            retained=retained_paths(predecessors,actual,supply,snaps)+link
            extension=after.copy()
            extension[:,connector>1200]=np.inf
            for x in (after,retained):
                x[:,connector>snap_limit]=np.inf
            data.update(detour=after,retain=retained,extension=extension,graph=actual)
            cases[key]=data
            if key=="broad":
                rr,cc=map(lambda v:np.floor(v).astype(int), ((~src.transform)*xy.T)[::-1])
                inside=(rr>=0)&(rr<src.height)&(cc>=0)&(cc<src.width)
                pre=src.read(src.descriptions.index("broad_consensus_w0")+1)
                event=src.read(src.descriptions.index("broad_consensus_w1")+1)
                dry=distance_transform_edt((wet==0)&(pre==0)&(event==0))*10
                live_arterial=np.array([r["class_name"] in {"primary","secondary","tertiary","trunk","unclassified","residential"}
                                        for r in rows]) & ~blocked & (hist==0)
                pool=np.intersect1d(np.unique(edges[live_arterial]),np.flatnonzero(inside))
                pool=pool[(dry[rr[pool],cc[pool]]>=30)&(nominal_paths[:,pool].min(axis=0)<=time_limit)]
                pool=np.setdiff1d(pool,supply)
    if not len(pool):
        raise ValueError("No model-screened temporary junctions")
    for d in cases.values():
        matrix=np.concatenate([dijkstra(d["graph"],directed=True,indices=pool[i:i+96])[:,d["snaps"]]
                               for i in range(0,len(pool),96)],axis=0)+d["connector"][None,:]*.06/speed
        matrix[:,d["connector"]>snap_limit]=np.inf
        d["temp_cost"]=matrix
    chosen,ranking=choose_sites(pool,cases,time_limit,ll)
    results=[]
    detailed=[]
    examples=[]
    # Use the same transfer in every flood scenario and compare against
    # rebalancing the original sites without adding any new physical site.
    reserve=150.
    rebalanced=np.array([original_stock[0]+75,original_stock[1]+75,original_stock[2]-reserve])
    if np.any(rebalanced<0):
        raise ValueError("Temporary stock transfer exceeds the assumed north stock")
    sites=[]
    osm_ids=list(graph["nodes"])
    for j,k in enumerate(chosen):
        node=pool[k]
        sites.append(dict(site=f"temporary_{j+1}",osm_node=int(osm_ids[node]),lonlat=ll[node].tolist(),
                          cadastral_status="unverified",prepositioned_inventory_assumption=True,**ranking[j]))
    joint={}
    for count in range(len(chosen)+1):
        costs={k:np.vstack((d["detour"],d["temp_cost"][chosen[:count]])) for k,d in cases.items()}
        joint[count]=(costs,common_stock_policy(cases,costs,original_stock,time_limit,reserve))
    for key,d in cases.items():
        policies=[("retain_nominal_shortest_tracks",d["retain"],original_stock,time_limit),
                  ("replan_45min",d["detour"],original_stock,time_limit),
                  ("replan_60min_sensitivity",d["detour"],original_stock,60.),
                  ("replan_45min_connector_1200m_sensitivity",d["extension"],original_stock,time_limit),
                  ("reallocate_original_sites_45min",d["detour"],rebalanced,time_limit)]
        for count in range(1,len(chosen)+1):
            costs=np.vstack((d["detour"],d["temp_cost"][chosen[:count]]))
            stock=np.r_[original_stock-[0,0,reserve],np.full(count,reserve/count)]
            policies.append((f"replan_with_{count}_temporary_sites_45min",costs,stock,time_limit))
        for count,(costs,stocks) in joint.items():
            policies.append((f"joint_stock_with_{count}_temporary_sites_45min",costs[key],stocks,time_limit))
        for name,cost,stock,limit in policies:
            if not np.isclose(stock.sum(),budget):
                raise ValueError("Stock level changed between plans")
            summary,records=scenario_metrics(key,name,d,cost,stock,limit)
            if name=="replan_45min":
                prior,= [r for r in recorded["outcomes"] if r["scenario"]==key and
                         r["policy"]=="wet_closure" and r["total_supply"]==budget]
                exclusive=cause_result[key]["exclusive"]
                reconstructed=sum(value["rations"] for reason,value in exclusive.items()
                                  if reason!="reachable_within_original_limits")
                if not (np.isclose(prior["unreachable_demand"],reconstructed,atol=1e-6) and
                        np.isclose(prior["served"],summary["served"],atol=1e-6)):
                    raise ValueError("Follow-up did not reproduce the preceding wet-closure result")
            results.append(summary); detailed.extend(records)
        gained=np.flatnonzero((d["detour"]<=time_limit).any(axis=0)&~(d["retain"]<=time_limit).any(axis=0))
        if len(gained):
            j=gained[d["demand"][gained].argmax()]
            i=int(d["detour"][:,j].argmin())
            end=d["snaps"][j]
            source=supply[i]
            _,new_trace=dijkstra(d["graph"],indices=source,directed=True,return_predecessors=True)
            record={"scenario":key,"unit_id":d["units"][j]["unit_id"],
                    "stock_source":specs[i]["id"],"status":"model route, not field verified"}
            examples.extend(filter(None,(
                route_feature(source,end,predecessors[i],ll,{**record,"route":"nominal route no longer feasible"}),
                route_feature(source,end,new_trace,ll,{**record,"route":"replanned modeled route",
                    "estimated_minutes_including_connectors":float(d["detour"][i,j])})
            )))
        if chosen:
            costs=np.vstack((d["detour"],d["temp_cost"][chosen]))
            stock=np.r_[original_stock-[0,0,reserve],np.full(len(chosen),reserve/len(chosen))]
            _,alloc,starts_idx,ends_idx=solve(costs,d["demand"],d["priority"],stock,time_limit)
            possible=np.flatnonzero((alloc>1e-8)&(starts_idx>=len(supply))&
                                    ~(d["detour"][:,ends_idx]<=time_limit).any(axis=0))
            if len(possible):
                arc=possible[alloc[possible].argmax()]
                i,j=int(starts_idx[arc]-len(supply)),ends_idx[arc]
                source=pool[chosen[i]]
                _,trace=dijkstra(d["graph"],indices=source,directed=True,return_predecessors=True)
                feature=route_feature(source,d["snaps"][j],trace,ll,{"scenario":key,"unit_id":d["units"][j]["unit_id"],
                    "stock_source":sites[i]["site"],"route":"temporary site modeled route",
                    "status":"prepositioned inventory assumption, not field verified",
                    "allocated_equivalents":float(alloc[arc]),
                    "estimated_minutes_including_connectors":float(costs[starts_idx[arc],j])})
                if feature is not None:
                    examples.append(feature)
    baseline_use={"fixed_transfer_rations":reserve,"fixed_transfer_donor":"north_ingress","candidate_pool_size":len(pool),
                  "screen":"OSM junction on non-motorway, non-broad-wet segment; 30 m from broad pre-event water, during-event water or unknown cells; reachable on nominal graph from an original site in 45 min.",
                  "selection":"Equal-weight sum of each scenario's newly reachable share of supported modeled demand. Greedy add, 600 m spacing.",
                  "joint_inventory_design":"A single stock split held constant in all three scenarios, with total 500 and up to 150 at temporary points. Maximizes mean coverage without reducing any scenario's served quantity from the inherited fixed-stock plan.",
                  "important":"Candidate junctions are assumed pre-stocked; no depot, on-site capacity, verified last-mile passage or present-day route condition is inferred."}
    out.mkdir(exist_ok=False,parents=True)
    for filename,rows in (("causes_per_grid.csv",sep),("comparisons.csv",results),("delivery_by_grid.csv",detailed)):
        write_csv(out/filename,rows)
    (out/"route_examples.geojson").write_text(json.dumps({"type":"FeatureCollection","features":examples},indent=2),
                                             encoding="utf-8")
    (out/"summary.json").write_text(json.dumps(dict(causes=cause_result,temporary_sites=sites,
        site_assumptions=baseline_use,site_order=[s["id"] for s in specs]+[s["site"] for s in sites],
        joint_inventory_by_candidate_count={str(k):value[1].tolist() for k,value in joint.items()},
        policy_results=results),indent=2),encoding="utf-8")
    print("Candidates",len(pool),"Chosen",len(chosen))
    for x in results:
        print(x["scenario"],x["policy"],round(x["coverage_fraction"]*100,2),round(x["total_gap"],2))
    print("Broad exclusive cause amounts",cause_result["broad"]["exclusive"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("graph_path","settings","a4","water","grid","earlier","out"):
        p.add_argument(key,type=Path)
    run(**vars(p.parse_args()))
