"""Replay an independent A/C land-boat-land handoff into grid 331_2533."""
import argparse
from collections import defaultdict
import csv
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from pyproj import Transformer
import rasterio
from rasterio.transform import array_bounds
from rasterio.windows import from_bounds
from scipy.ndimage import distance_transform_edt, label
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from allocate_a5_scenarios import CASES, adjacency, write_csv
from check_a5_reachability_alternatives import route_feature
from optimize_a5_robust_stock import optimize
from replay_a5_dry_handoff import screen
from replay_a5_extra_segments import FIVE, inventory
from replay_a5_grid6_floor import GRID, LEVELS
from replay_a5_restoration_stock import run as replay

BOAT_LIMITS=(0,25,50,75)
BOAT_SETTINGS={"nominal":(6,10),"slow":(4,15),"ready_transfer":(6,7)}
BOUNDS=(328000,2530000,335000,2537000)
B_HANDOFF="4804714834"
TO_LL=Transformer.from_crs(32649,4326,always_xy=True)


def geom_feature(points, kind, meta):
    x,y=np.asarray(points).T
    lon,lat=TO_LL.transform(x,y)
    return dict(type="Feature",properties=dict(kind=kind,**meta),
                geometry=dict(type="LineString",coordinates=list(zip(lon.tolist(),lat.tolist()))))


def xy_cells(transform, coords):
    c,r=np.floor((~transform)*np.asarray(coords).T).astype(int)
    return r,c


def in_raster(r,c,shape):
    return (r>=0)&(r<shape[0])&(c>=0)&(c<shape[1])


def road_graph(graph,case,blocked,weights,transform,dry,b_node):
    closed=blocked|graph["closure_reasons"][case]["wet"]|graph["closure_reasons"][case]["unknown"]
    closed|=np.isin(graph["edges"],b_node).any(axis=1)
    starts,ends=graph["xy"][graph["edges"]].transpose((1,0,2))
    w,s,e,n=array_bounds(*dry.shape,transform)
    local=((np.maximum(starts,ends)>=[w,s])&(np.minimum(starts,ends)<=[e,n])).all(axis=1)
    for i in np.flatnonzero(local & ~closed):
        n=max(2,int(np.ceil(np.linalg.norm(ends[i]-starts[i])/5))+1)
        r,c=xy_cells(transform,np.linspace(starts[i],ends[i],n))
        inside=in_raster(r,c,dry.shape)
        closed[i]=not dry[r[inside],c[inside]].all()
    return adjacency(len(graph["ids"]),graph["starts"],graph["ends"],graph["keep"],weights,closed)


def shoreline(wet,dry):
    """Directed pairs from a wet cell to a four-neighbor dry cell."""
    ix=np.arange(wet.size).reshape(wet.shape)
    pairs=( (ix[:,:-1],ix[:,1:]),(ix[:,1:],ix[:,:-1]),
            (ix[:-1,:],ix[1:,:]),(ix[1:,:],ix[:-1,:]) )
    water,bank=[],[]
    for a,b in pairs:
        keep=wet.ravel()[a]&dry.ravel()[b]
        water.extend(a[keep])
        bank.extend(b[keep])
    return np.array(water,dtype=int),np.array(bank,dtype=int)


def water_graph(wet, water_cell, bank_cell, walk_m, kmh, foot_kmh, components, excluded):
    ix=np.arange(wet.size).reshape(wet.shape)
    h=wet[:,:-1]&wet[:,1:]
    v=wet[:-1,:]&wet[1:,:]
    a=np.r_[ix[:,:-1][h],ix[:-1,:][v]]
    b=np.r_[ix[:,1:][h],ix[1:,:][v]]
    shore_cost={}
    for w,bank in zip(water_cell,bank_cell,strict=True):
        if components[bank]!=excluded and walk_m[bank]<=250 and (w not in shore_cost or walk_m[bank]<walk_m[shore_cost[w]]):
            shore_cost[w]=bank
    landing=np.asarray(list(shore_cost),dtype=int)
    dry_bank=np.asarray(list(shore_cost.values()),dtype=int)
    transfer=(10+walk_m[dry_bank])*.06/foot_kmh
    g=csr_matrix((np.r_[np.full(a.size*2,.6/kmh),transfer],
                  (np.r_[a,b,np.full(landing.size,wet.size)],np.r_[b,a,landing])),
                 shape=(wet.size+1,wet.size+1))
    minutes,pred=dijkstra(g,indices=wet.size,return_predecessors=True)
    return minutes,pred,shore_cost


def prepare_water(raster,screens):
    result={}
    with rasterio.open(raster) as ds:
        window=from_bounds(*BOUNDS,ds.transform).round_offsets().round_lengths()
        band=lambda k:ds.read(ds.descriptions.index(k)+1,window=window)
        for k in CASES:
            transform,dry,_,_,_,_=screens[k]
            assert ds.window_transform(window)==transform
            wet=(band("domain")==1)&(band(k+"_w1")==1)&(band(k+"_w0")!=255)&(band(k+"_new")!=255)
            result[k]=(wet,distance_transform_edt(wet,sampling=10).ravel(),*shoreline(wet,dry))
    return result


def centres(transform,shape,indices):
    r,c=np.unravel_index(indices,shape)
    return np.column_stack(transform*(c+.5,r+.5))


def run(root,out,*,external_evaluate=None, external_routes=None, extra_block=None):
    raster,screens=screen(root,BOUNDS)
    water=prepare_water(raster,screens)
    base_run=root/"runs/a5_grid6_handoff_v2/handoffs.csv"
    with base_run.open(newline="",encoding="utf8") as f:
        base_routes={(r["AB_state"],r["scenario"],r["hub"]):float(r["total_min"])
                     for r in csv.DictReader(f) if r["road_plan"]==FIVE and
                     r["mode"]=="dry_approach_conditional" and r["total_min"]}
    feet=4
    routes={}; independent={}; features=[]; checks=[]; rows=[]; reductions=[]

    def adjust(plan,state,case,g,od,graph,hubs,model,cfg,weights,blocked):
        if plan!=FIVE:
            return
        transform,dry,clear,terminal,walk_m,dry_pred=screens[case]
        wet,water_clear,water_cell,bank_cell=water[case]
        graph_closed=road_graph(graph,case,blocked,weights,transform,dry,
                                [hubs[1],graph["ids"].index(B_HANDOFF)])
        road_dist,road_pred=dijkstra(graph_closed,indices=hubs,return_predecessors=True,limit=45)
        xy=graph["xy"]
        rr,cc=xy_cells(transform,xy)
        m=np.flatnonzero(in_raster(rr,cc,dry.shape))
        local_edges=np.array([not edge["class_name"].startswith("motorway") for edge in graph["roads"]])
        local_nodes=np.unique(graph["edges"][local_edges])
        nodes=m[(clear[rr[m],cc[m]]>=20)&np.isin(m,local_nodes)&np.isfinite(road_dist[[0,2]][:,m]).any(axis=0)]
        independent_cost=np.full(4,np.inf)
        for h in (0,2):
            if h==0 and state=="A_cut":
                continue
            pos=rr[nodes]*dry.shape[1]+cc[nodes]
            dry_centres=centres(transform,dry.shape,pos)
            walk=walk_m[pos]+np.linalg.norm(dry_centres-xy[nodes],axis=1)
            times=road_dist[h,nodes]+walk*.06/cfg["assumed_connector_speed_kmh"]
            times[walk>800]=np.inf
            if not len(times) or times.min()>cfg["minutes_one_way_limit"]:
                continue
            j=int(times.argmin())
            node=int(nodes[j])
            independent_cost[h]=times[j]
            trace=[int(pos[j])]
            while dry_pred[trace[-1]]>=0:
                trace.append(int(dry_pred[trace[-1]]))
            assert dry.ravel()[trace].all() and terminal.ravel()[trace[-1]]
            meta=dict(AB_state=state,scenario=case,profile="independent_dry",hub="ABC"[h],
                      osm_launch_node=graph["ids"][node],minutes=float(times[j]))
            f=route_feature(hubs[h],node,road_pred[h],graph["ll"],dict(kind="vehicle",**meta))
            if f:
                features.append(f)
            features.append(geom_feature(np.vstack((xy[node],centres(transform,dry.shape,trace))),"receive",meta))
        independent[state,case]=independent_cost
        nc=centres(transform,dry.shape,bank_cell)
        nearby=cKDTree(nc).query_ball_point(xy[nodes],120)
        land=[]
        for node,options in zip(nodes,nearby,strict=True):
            for shore in sorted(options):
                length=float(np.linalg.norm(xy[node]-nc[shore]))
                points=np.linspace(xy[node],nc[shore],max(2,int(np.ceil(length/2.5))+1))
                r,c=xy_cells(transform,points)
                if dry[r,c].all():
                    land.append((int(node),shore,length))
        components=label(dry)[0].ravel()
        groups={int(components[bank_cell[s]]) for _,s,_ in land}
        for profile,(kmh,handling) in BOAT_SETTINGS.items():
            graphs={q:water_graph(wet,water_cell,bank_cell,walk_m,kmh,feet,components,q) for q in sorted(groups)}
            result=np.full(4,np.inf)
            for h in (0,2):
                options=[]
                for node,s,length in land:
                    if (h==0 and state=="A_cut") or not np.isfinite(road_dist[h,node]):
                        continue
                    component=int(components[bank_cell[s]])
                    time=graphs[component][0][water_cell[s]]
                    if np.isfinite(time):
                        options.append((road_dist[h,node]+(length+10)*.06/feet+handling+time,node,s,length,component))
                record=dict(AB_state=state,scenario=case,profile=profile,hub="ABC"[h],
                            dry_road_nodes=len(nodes), connected_pairs=len(options), minutes=None,
                            eligible=False,osm_launch_node="",road_min=None,launch_m=None,boat_m=None,landing_m=None,
                            max_handling_min=None, narrow_water_share=None,
                            launch_lon=None,launch_lat=None,landing_lon=None,landing_lat=None)
                if options:
                    total,node,s,length,component=min(options)
                    _,pred,landings=graphs[component]
                    record["minutes"]=float(total)
                    start=int(water_cell[s])
                    path=[start]
                    while int(pred[path[-1]])!=wet.size:
                        path.append(int(pred[path[-1]]))
                    end=int(landings[path[-1]])
                    assert components[end]!=component
                    walking=[end]
                    while int(dry_pred[walking[-1]])>=0:
                        walking.append(int(dry_pred[walking[-1]]))
                    assert wet.ravel()[path].all() and dry.ravel()[walking].all() and terminal.ravel()[walking[-1]]
                    assert abs(total-(float(road_dist[h,node])+(length+20+walk_m[end])*.06/feet+
                                      handling+(len(path)-1)*.6/kmh))<1e-7
                    water_xy=centres(transform,wet.shape,path)
                    dry_xy=centres(transform,dry.shape,walking)
                    lon,lat=TO_LL.transform(*nc[s])
                    end_lon,end_lat=TO_LL.transform(*dry_xy[0])
                    record.update(eligible=bool(total<=cfg["minutes_one_way_limit"]),
                                  max_handling_min=cfg["minutes_one_way_limit"]-total+handling,
                                  narrow_water_share=float(np.mean(water_clear[path]<20)),osm_launch_node=graph["ids"][node],
                                  road_min=float(road_dist[h,node]),launch_m=length+10,
                                  boat_m=(len(path)-1)*10,landing_m=10+walk_m[end],
                                  launch_lon=lon,launch_lat=lat,landing_lon=end_lon,landing_lat=end_lat)
                    if record["eligible"]:
                        result[h]=total
                        feat=route_feature(hubs[h],node,road_pred[h],graph["ll"],dict(kind="vehicle",**record))
                        if feat:
                            features.append(feat)
                        features.extend((geom_feature([xy[node],nc[s],water_xy[0]],"launch",record),
                                         geom_feature(water_xy if len(path)>1 else [water_xy[0],water_xy[0]],"boat",record),
                                         geom_feature(np.vstack((water_xy[-1],dry_xy)),"receive",record)))
                checks.append(record)
            routes[state,case,profile]=result
        if external_routes is not None:
            external_routes(state,case,graph,hubs,cfg,weights,blocked,screens[case])

    def evaluate(plan,state,stock_label,data,od,stock,cfg):
        if plan!=FIVE:
            return
        if external_evaluate is not None:
            external_evaluate(state,stock_label,data,od,stock,cfg,base_routes,independent,routes)
            return
        index={k:next(i for i,r in enumerate(data[k]["units"]) if r["unit_id"]==GRID) for k in CASES}
        dry_costs={k:od[k].copy() for k in CASES}
        for k,i in index.items():
            dry_costs[k][:,i]=[base_routes.get((state,k,h),np.inf) for h in "ABC"]+[np.inf]
        empty=dict.fromkeys(CASES,0)
        modes=[("dry",0),("independent_dry",0)]+[(p,q) for p in BOAT_SETTINGS for q in BOAT_LIMITS if q]
        for level in LEVELS:
            base=None
            for profile,throughput in modes:
                costs={k:dry_costs[k].copy() for k in CASES}
                floors={k:np.zeros_like(data[k]["demand"]) for k in CASES}
                caps={}
                metrics={}
                for k,i in index.items():
                    if profile!="dry":
                        costs[k][:,i]=np.minimum(costs[k][:,i],independent[state,k])
                    boat=np.zeros(costs[k].shape,bool)
                    dry=np.isfinite(costs[k][:,i])
                    if throughput:
                        w=routes[state,k,profile]
                        boat[:,i]=np.isfinite(w)&~dry
                        costs[k][boat[:,i],i]=w[boat[:,i]]
                    caps[k]=[(boat,throughput)]
                    demand=data[k]["demand"][i]
                    request=demand if level=="full" else float(level)
                    cap=min(demand,stock[dry].sum()+min(throughput,stock[boat[:,i]].sum()))
                    floors[k][i]=min(request,cap)
                    metrics[k]=(float(request),float(cap),boat[:,i])
                if base is not None and all(np.array_equal(costs[k],dry_costs[k]) for k in CASES):
                    ans,ship,base_grid=base
                else:
                    ans,ship=optimize(data,costs,stock,empty,cfg,temporary_capacity=500,
                                      grid_floors=floors,flow_caps=caps if throughput else None,include_flows=True)
                    if base is None:
                        base_grid={(s["scenario"],s["unit_id"]):s["delivered"] for s in ship}
                        base=ans,ship,base_grid
                for k,i in index.items():
                    v=ans["scenarios"][k]
                    ask,cap,mask=metrics[k]
                    marks=dict(AB_state=state,scenario=k,profile=profile,throughput=throughput,level=level,**stock_label)
                    count=sum(s["rations"] for s in ans["shipments"] if s["scenario"]==k and
                              s["target_index"]==i and mask[s["site_index"]])
                    target=next(s["delivered"] for s in ship if s["scenario"]==k and s["unit_id"]==GRID)
                    assert count<=throughput+1e-5 and target>=min(ask,cap)-1e-5 and target<=cap+1e-5
                    rows.append(dict(**marks,requested=ask,attainable=cap,feasible=ask<=cap+1e-6,grid_delivered=target,
                                     boat_delivered=count,total_delivered=v["delivered"],top10_coverage=v["top10_coverage"],
                                     gap=v["gap"],worst_gap=ans["worst_gap_rations"],
                                     worst_gap_delta=ans["worst_gap_rations"]-base[0]["worst_gap_rations"]))
                    for s in ship:
                        if s["scenario"]==k and s["unit_id"]!=GRID:
                            diff=base_grid[k,s["unit_id"]]-s["delivered"]
                            if diff>.005:
                                reductions.append(dict(**marks,unit_id=s["unit_id"],reduction=diff))

    def stocks():
        for row in inventory():
            if row["policy"].split("_")[1]=="0":
                yield row

    inputs,*_=replay(root,out,inventory_factory=stocks,baseline_only=False,evaluate=evaluate,
                      adjust_costs=adjust,extra_block=extra_block,plans=(FIVE,))
    if external_evaluate is not None:
        return (*inputs,raster,base_run),features
    out.mkdir(parents=True,exist_ok=False)
    for name,items in (("outcomes",rows),("handoffs",checks),("reduced_grids",reductions)):
        if items:
            write_csv(out/f"{name}.csv",items)
    (out/"routes.geojson").write_text(json.dumps(dict(type="FeatureCollection",features=features))+"\n",encoding="utf8")
    hashes={}
    for p in dict.fromkeys((*inputs,raster,base_run)):
        with p.open("rb") as f:
            hashes[p.relative_to(root).as_posix()]=file_digest(f,"sha256").hexdigest()
    result=dict(rows=len(rows),handoff_rows=len(checks),reduced_rows=len(reductions),features=len(features),
                profiles=BOAT_SETTINGS,capacity_cases=BOAT_LIMITS,foot_kmh=feet,
                input_sha256=hashes,water_depth="unknown",field_status="conditional_unverified")
    (out/"summary.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(json.dumps({k:v for k,v in result.items() if k!="input_sha256"}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    run(**vars(parser.parse_args()))
