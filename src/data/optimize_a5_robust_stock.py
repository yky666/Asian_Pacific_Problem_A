"""Minimize worst scenario coverage gap, then protect high-priority A4 grids."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from scipy.ndimage import distance_transform_edt
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from allocate_a5_scenarios import CASES, adjacency, graph_records, road_masks, write_csv
from check_a5_reachability_alternatives import route_feature, targets


def rank10(rows):
    scored=sorted((r for r in rows if r["priority_rank"]),key=lambda r:int(r["priority_rank"]))
    return {r["unit_id"] for r in scored[:10]}


def optimize(data, costs, fixed, floors, cfg, *, temporary_capacity=150, include_flows=False, grid_floors=None, flow_caps=None):
    """One common integer stock vector, with separate dispatches by scenario."""
    limit=cfg["minutes_one_way_limit"]
    budget=cfg["main_supply_equivalents"]
    ns=costs["strict"].shape[0]
    arcs={k:np.where(costs[k]<=limit) for k in CASES}
    high_grid_count=sum(int(data[k]["top"].sum()) for k in CASES)
    n=ns+3+high_grid_count+sum(len(t) for _,t in arcs.values())
    # Common stock, the three worst-case metrics, fully served grid flags, and dispatch flows.
    z,h,m=ns,ns+1,ns+2
    flag_cursor=ns+3
    cursor=flag_cursor+high_grid_count
    count=2+sum(ns+len(data[k]["demand"])+4+int(data[k]["top"].sum()) for k in CASES)
    count+=sum(len(v) for v in flow_caps.values()) if flow_caps is not None else 0
    mat=lil_matrix((count,n))
    upper=np.zeros(count)
    lower=np.full(count,-np.inf)
    mat[0,:ns]=1
    lower[0]=upper[0]=budget
    mat[1,3:ns]=1
    upper[1]=temporary_capacity
    objective_total=np.zeros(n)
    objective_priority=np.zeros(n)
    objective_full=np.zeros(n)
    objective_minutes=np.zeros(n)
    offsets={}
    row=2
    for k in CASES:
        supply,target=arcs[k]
        d=data[k]["demand"]
        top=data[k]["top"]
        cols=np.arange(cursor,cursor+len(target))
        offsets[k]=cols
        cursor+=len(target)
        mat[row+np.arange(ns),np.arange(ns)]=-1
        mat[row+supply,cols]=1
        row+=ns
        mat[row+target,cols]=1
        upper[row:row+len(d)]=d
        if grid_floors is not None:
            lower[row:row+len(d)]=grid_floors[k]
        row+=len(d)
        mat[row,z]=1
        mat[row,cols]=-1/d.sum()
        row+=1
        top_total=d[top].sum()
        if top_total:
            mat[row,h]=1
            mat[row,cols[top[target]]]=-1/top_total
            objective_priority[cols[top[target]]]=-1/top_total/len(CASES)
        row+=1
        mat[row,cols]=-1
        upper[row]=-floors[k]
        row+=1
        top_idx=np.flatnonzero(top)
        flags=np.arange(flag_cursor,flag_cursor+len(top_idx))
        flag_cursor+=len(top_idx)
        mat[row,m]=1
        mat[row,flags]=-1
        row+=1
        for position,flag in zip(top_idx,flags,strict=True):
            mat[row,flag]=d[position]
            mat[row,cols[target==position]]=-1
            row+=1
        objective_full[flags]=-1
        objective_total[cols]=-1/d.sum()/len(CASES)
        objective_minutes[cols]=costs[k][supply,target]
        if flow_caps is not None:
            for mask,cap in flow_caps.get(k,()):
                mat[row,cols[mask[supply,target]]]=1
                upper[row]=cap
                row+=1
    assert row==count
    lb=np.zeros(n)
    ub=np.full(n,np.inf)
    ub[[z,h]]=1
    ub[m]=10
    ub[ns+3:ns+3+high_grid_count]=1
    if fixed is not None:
        lb[:ns]=ub[:ns]=fixed
    integer=np.zeros(n)
    integer[:ns]=1
    integer[ns+3:ns+3+high_grid_count]=1
    constraints=[LinearConstraint(mat.tocsr(),lower,upper)]
    coefficients=np.zeros((3,n))
    coefficients[0,z],coefficients[1,h],coefficients[2,m]=-1,-1,-1
    result=None
    stages=[]
    for obj in (coefficients[0],coefficients[1],objective_priority,coefficients[2],
                objective_full,objective_total,objective_minutes):
        if not np.any(obj):
            continue
        result=milp(obj,integrality=integer,bounds=Bounds(lb,ub),constraints=constraints,
                    options={"mip_rel_gap":1e-8})
        if not result.success:
            raise ValueError(f"Robust allocation failed: {result.message}")
        optimum=float(obj@result.x)
        stages.append(optimum)
        constraints.append(LinearConstraint(obj[None,:],-np.inf,optimum+2e-7))
    stock=np.rint(result.x[:ns]).astype(int)
    if stock.sum()!=budget or stock[3:].sum()>temporary_capacity:
        raise ValueError("Common inventory constraint violated")
    outputs, per_grid, shipments = {}, [], []
    for k in CASES:
        src,target=arcs[k]
        delivered=np.zeros_like(data[k]["demand"])
        used=np.zeros(ns)
        flow=np.maximum(0,result.x[offsets[k]])
        if include_flows:
            shipments.extend({"scenario": k, "site_index": int(a), "target_index": int(b), "rations": float(value)}
                             for a, b, value in zip(src, target, flow, strict=True) if value > 1e-7)
        np.add.at(delivered,target,flow)
        np.add.at(used,src,flow)
        d=data[k]["demand"]
        top=data[k]["top"]
        available=stock[:,None]>0
        potential=(costs[k]<=limit).any(axis=0)
        reach=((costs[k]<=limit)&available).any(axis=0)
        gap=(d-delivered).clip(0).sum()
        if np.any(used>stock+1e-5) or np.any(delivered>d+1e-5) or delivered.sum()+1e-5<floors[k]:
            raise ValueError(f"Invalid recourse solution for {k}")
        outputs[k]={"demand":float(d.sum()),"delivered":float(delivered.sum()),
            "coverage":float(delivered.sum()/d.sum()),"gap":float(gap),
            "unreachable":float(d[~reach].sum()),"reachable_grids":int(reach.sum()),
            "potentially_reachable_grids_including_empty_sites":int(potential.sum()),
            "top10_supported_demand":float(d[top].sum()),
            "top10_delivered":float(delivered[top].sum()),
            "top10_coverage":float(delivered[top].sum()/d[top].sum()) if d[top].sum() else None,
            "top10_grids_positive_supported_demand":int(top.sum()),
            "top10_grids_served":int(((delivered>1e-6)&top).sum()),
            "top10_grids_fully_served":int(((delivered>=d-1e-6)&top).sum()),
            "used_stock_by_site":used.tolist()}
        for i, record in enumerate(data[k]["units"]):
            per_grid.append({"scenario":k,"unit_id":record["unit_id"],"a4_top10":bool(top[i]),
                             "supported_demand":float(d[i]),"delivered":float(delivered[i]),
                             "reachable":bool(reach[i])})
    return {"stock":stock.tolist(),"scenarios":outputs,
            "worst_coverage":min(v["coverage"] for v in outputs.values()),
            "worst_gap_rations":max(v["gap"] for v in outputs.values()),
            "worst_top10_coverage":min(v["top10_coverage"] for v in outputs.values()
                                        if v["top10_coverage"] is not None),"objectives":stages, **({"shipments": shipments} if include_flows else {})},per_grid


def path_audit(g, orig, temporary, ll, label, offset):
    forward, predecess=dijkstra(g,indices=orig,directed=True,return_predecessors=True)
    back, reverse=dijkstra(g.T.tocsr(),indices=orig,directed=True,return_predecessors=True)
    metrics,features=[],[]
    for site,node in temporary:
        f=forward[:,node]+offset
        b=back[:,node]+offset
        result={"site":site,"graph":label,"from_each_original_minutes":[float(x) if np.isfinite(x) else None for x in f],
                "to_each_original_minutes":[float(x) if np.isfinite(x) else None for x in b],
                "same_origin_bidirectional_count":int((np.isfinite(f)&np.isfinite(b)).sum())}
        metrics.append(result)
        for mode,dist,table in (("inbound",f,predecess),("outbound",b,reverse)):
            if not np.isfinite(dist).any():
                continue
            ix=int(dist.argmin())
            tagged={"site":site,"graph":label,"direction":mode,"original_index":ix,
                    "estimated_minutes":float(dist[ix]),"field_verified":False}
            feature=route_feature(orig[ix],node,table[ix],ll,tagged)
            if feature:
                if mode=="outbound":
                    feature["geometry"]["coordinates"].reverse()
                features.append(feature)
    return metrics,features


def prepare_problem(graph_path,settings,a4,water,grid,alternatives,cover,dem):
    graph=json.loads(graph_path.read_bytes())
    cfg=json.loads(settings.read_bytes())
    known=json.loads(alternatives.read_bytes())
    rows,ll,xy,fwd,edges,start,end,length,starts,ends,keep,times=graph_records(graph)
    ids={int(k):i for i,k in enumerate(graph["nodes"])}
    specs=cfg["supply_road_access_candidates"]
    local=np.array([not r["class_name"].startswith("motorway") for r in rows])
    local_nodes=np.unique(edges[local])
    tree=cKDTree(xy[local_nodes])
    supplied=np.column_stack(fwd.transform([v["lon"] for v in specs],[v["lat"] for v in specs]))
    offsets,positions=tree.query(supplied)
    orig=local_nodes[positions]
    temps=[(s["site"],ids[s["osm_node"]]) for s in known["temporary_sites"]]
    site=np.r_[orig,[i for _,i in temps]].astype(int)
    offsets=np.r_[offsets,np.zeros(len(temps))]
    speed=cfg["assumed_connector_speed_kmh"]
    l,b,r,t=cfg["g80_reported_corridor_proxy_bbox"]
    lon,lat=ll[edges].mean(axis=1).T
    reported=np.array(["G80" in (road["ref"] or "") for road in rows]) & (
        (lon>=l)&(lon<=r)&(lat>=b)&(lat<=t))
    if not reported.any():
        raise ValueError("Inherited G80 corridor proxy lost the mapped segments")
    bridge=np.array([road["bridge"] not in (None,"no") for road in rows])
    with rasterio.open(grid) as ds:
        frame_band = ds.descriptions.index("domain") + 1 if "domain" in ds.descriptions else 7
        frame=ds.read(frame_band)==1
        profile=ds.profile
    with a4.open(newline="",encoding="utf-8-sig") as f:
        raw=list(csv.DictReader(f))
    data={}; matrix={}; stress={}; roads_audit={}; geo=[]
    nominal=adjacency(len(ll),starts,ends,keep,times,np.zeros(len(rows),bool))
    roads_audit["nominal"],features=path_audit(nominal,orig,temps,ll,"nominal",offsets[:3]*.06/speed)
    geo.extend(features)
    terrain={}
    with rasterio.open(water) as src, rasterio.open(cover) as land, rasterio.open(dem) as elevations:
        affine=src.transform
        if (src.shape,affine,src.crs)!=(frame.shape,profile["transform"],profile["crs"]):
            raise ValueError("Incompatible input water raster")
        for label,j in temps:
            x,y=xy[j]
            converter=Transformer.from_crs(32649,land.crs,always_xy=True)
            samples=[(x+dx,y+dy) for dx in range(-90,91,10) for dy in range(-90,91,10)
                     if dx*dx+dy*dy<=90**2]
            points=list(zip(*converter.transform(*np.asarray(samples).T)))
            classes=np.array(list(land.sample(points)))[:,0]
            tr=Transformer.from_crs(32649,elevations.crs,always_xy=True)
            around=list(zip(*tr.transform([x,x+30,x-30,x,x],[y,y,y,y+30,y-30])))
            z=np.array(list(elevations.sample(around)))[:,0]
            if not np.isfinite(z).all():
                raise ValueError(f"No elevation for {label}")
            slope=float(np.rad2deg(np.arctan(np.hypot(z[1]-z[2],z[3]-z[4])/60)))
            terrain[label]={"lonlat":ll[j].tolist(),"osm_node":int(list(graph["nodes"])[j]),
                            "DSM_orthometric_m":float(z[0]),"DSM_slope_deg_60m":slope,
                            "worldcover_2021_within_90m":{str(k):int(v) for k,v in
                               zip(*np.unique(classes,return_counts=True),strict=True)},
                            "incident_roads":[roads for roads,pair in zip(rows,edges,strict=True) if j in pair],
                            "scenario_pixel_and_safe_buffer":{}}
        for k in CASES:
            relevant=[row for row in raw if row["scenario"]==k]
            top10=rank10(relevant)
            prefix = f"{k}_consensus" if f"{k}_consensus_new" in src.descriptions else k
            wet,pre,event = (src.read(src.descriptions.index(f"{prefix}_{band}")+1)
                             for band in ("new","w0","w1"))
            dry=distance_transform_edt((wet==0)&(pre==0)&(event==0))*10
            for label,j in temps:
                px,py=(~affine)*xy[j]
                rr,cc=int(np.floor(py)),int(np.floor(px))
                terrain[label]["scenario_pixel_and_safe_buffer"][k]={"new":int(wet[rr,cc]),
                    "pre_water":int(pre[rr,cc]),"event_water":int(event[rr,cc]),
                    "distance_m_to_water_or_unknown_cell_center":float(dry[rr,cc])}
            history,unknown=road_masks(start,end,length,wet,affine,frame)
            blocked=reported | ((history>=cfg["wet_edge_min_hit_share"])&
                              (history*length>=cfg["wet_edge_min_hit_length_m"])&~bridge)
            actual=adjacency(len(ll),starts,ends,keep,times*(1+2*history+.5*unknown),blocked)
            stress_block=blocked | ((unknown>=cfg["unknown_edge_stress_share"])&~bridge)
            adverse=adjacency(len(ll),starts,ends,keep,times*(1+2*history+.5*unknown),stress_block)
            units,pop,priority,snaps,connector=targets(relevant,wet,affine,local_nodes,tree)
            d=pop*cfg["ration_per_exposed_person"]
            data[k]={"units":units,"demand":d,"priority":priority,
                     "top":np.array([row["unit_id"] in top10 for row in units]),
                     "top10_keys":sorted(top10)}
            for output,g,kind in ((matrix,actual,k),(stress,adverse,k+"_unknown_closed")):
                m=dijkstra(g,indices=site,directed=True)[:,snaps]+(offsets[:,None]+connector[None,:])*.06/speed
                m[:,connector>cfg["last_mile_snap_limit_m"]]=np.inf
                output[k]=m
                roads_audit[kind],features=path_audit(g,orig,temps,ll,kind,offsets[:3]*.06/speed)
                geo.extend(features)
    prev={k:next(v for v in known["policy_results"] if v["scenario"]==k and v["policy"]=="replan_45min")["served"]
          for k in CASES}
    floors={k:max(0,value-1e-6) for k,value in prev.items()}
    site_names=[s["id"] for s in specs]+[p[0] for p in temps]
    return cfg,data,matrix,stress,floors,site_names,terrain,roads_audit,geo


def main(graph_path,settings,a4,water,grid,alternatives,cover,dem,out):
    cfg,data,matrix,stress,floors,site_names,terrain,roads_audit,geo=prepare_problem(
        graph_path,settings,a4,water,grid,alternatives,cover,dem)
    outcomes={}; per_grid=[]
    free={k:0 for k in CASES}
    plans=[("prior_rebalance",[0,1,2],[250,250,0],free),
           ("robust_original",[0,1,2],None,free),
           ("robust_with_first",[0,1,2,3],None,free),
           ("robust_with_second",[0,1,2,4],None,free),
           ("robust_with_both",[0,1,2,3,4],None,free),
           ("both_with_previous_service_floor",[0,1,2,3,4],None,floors)]
    for name,pick,fixed,minimum in plans:
        costs={k:v[pick] for k,v in matrix.items()}
        outcome,records=optimize(data,costs,fixed,minimum,cfg)
        outcome["site_order"]=[site_names[i] for i in pick]
        outcomes[name]=outcome
        per_grid.extend(dict(plan=name,**r) for r in records)
    critical=outcomes["robust_with_both"]["stock"]
    for mode,costs in (("same_stock_unknown_road_stress",stress),("same_stock_no_temporary_preposition",
                        {k:np.vstack((v[:3],np.full_like(v[3:],np.inf))) for k,v in matrix.items()})):
        outcome,records=optimize(data,costs,critical,free,cfg)
        outcome["site_order"]=site_names
        outcomes[mode]=outcome
        per_grid.extend(dict(plan=mode,**r) for r in records)
    out.mkdir(exist_ok=True,parents=True)
    (out/"robust_results.json").write_text(json.dumps({"plan_results":outcomes,
        "top10_by_scenario":{k:v["top10_keys"] for k,v in data.items()},
        "model":"Integer common stock, lexicographic max-min coverage, max-min and mean top-10 ration coverage, minimum and sum of fully served top-10 grids, mean overall coverage, then transport minutes.",
        "top10_definition":"Use each A4 scenario’s ten highest priority grid ranks. Exclude unsupported population from ration denominator; report counts separately."},indent=2),encoding="utf8")
    (out/"site_access.json").write_text(json.dumps({"sites":terrain,"route_audit":roads_audit,
        "preposition_note":"Map and raster evidence only. No supply yard, unloading capacity, road use permission or disaster-time opening verified."},indent=2),encoding="utf8")
    (out/"site_routes.geojson").write_text(json.dumps({"type":"FeatureCollection","features":geo}),encoding="utf8")
    write_csv(out/"robust_by_grid.csv",per_grid)
    for name,result in outcomes.items():
        print(name,result["stock"])
        for scenario,row in result["scenarios"].items():
            print(scenario,round(row["coverage"]*100,2),round(row["gap"],2),
                  round(row["top10_coverage"]*100,2),row["top10_grids_served"],row["top10_grids_fully_served"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("graph_path","settings","a4","water","grid","alternatives","cover","dem","out"):
        p.add_argument(name,type=Path)
    main(**vars(p.parse_args()))
