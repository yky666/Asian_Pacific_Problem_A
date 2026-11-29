"""Audit conditional air relief and G209 denial with the five-link A5 allocator."""
import argparse
from collections import defaultdict
import csv
from hashlib import file_digest
import json
from pathlib import Path
import re

import numpy as np
import rasterio
from scipy.ndimage import distance_transform_edt
from scipy.sparse.csgraph import dijkstra

from allocate_a5_scenarios import CASES, write_csv
from optimize_a5_robust_stock import optimize
from replay_a5_dry_handoff import screen
from replay_a5_grid6_boat import (
    BOUNDS, B_HANDOFF, GRID, TO_LL, centres, geom_feature, in_raster, road_graph,
    run as boat_replay, xy_cells,
)

WC="runs/a5_uav_inputs_v1/worldcover_10m.tif"
WC_METADATA="runs/a5_uav_inputs_v1/worldcover_source.json"
AIR_CAPS=(25,50,75)
AIR_KMH=30
AIR_MAX_M=5000
SETUP_MIN=12


def g209(graph):
    return np.array([bool(re.search(r"(?<![A-Za-z0-9])G209(?![0-9])",r["ref"] or ""))
                     for r in graph["roads"]])


def choices(root):
    _,rasters=screen(root,BOUNDS)
    transform=rasters["strict"][0]
    with rasterio.open(root/WC) as ds:
        assert ds.transform==transform and ds.crs.to_epsg()==32649
        land=ds.read(1)
    common=np.logical_and.reduce([rasters[k][1] for k in CASES])
    land=land[:common.shape[0],:common.shape[1]]
    open_land=np.isin(land,[30,40,60])
    dry_buffer=distance_transform_edt(common,sampling=10)
    field_buffer=distance_transform_edt(common&open_land,sampling=10)
    ix=np.arange(common.size)
    xy=centres(transform,common.shape,ix)
    interior=(xy[:,0]>=331050)&(xy[:,0]<=331950)&(xy[:,1]>=2533050)&(xy[:,1]<=2533950)
    rx=np.flatnonzero(interior&(dry_buffer.ravel()>=40)&(field_buffer.ravel()>=25))
    if not len(rx):
        raise ValueError("No receiving cells in common support")
    # Prefer the largest clearance from water and non-open land, then grid centre.
    best=min(rx,key=lambda j:(-field_buffer.ravel()[j],-dry_buffer.ravel()[j],
                              np.linalg.norm(xy[j]-[331500,2533500])))
    return transform,common,dry_buffer,field_buffer,xy,xy[best],len(rx),int(land.ravel()[best])


def run(root,out):
    transform,common,dry_buffer,field_buffer,xy,receiver,n_rx,rx_class=choices(root)
    _, prior_screen=screen(root)
    old=root/"runs/a5_grid6_handoff_v2/handoffs.csv"
    with old.open(newline="",encoding="utf8") as f:
        b_links={(r["AB_state"],r["scenario"]):r for r in csv.DictReader(f)
                 if r["road_plan"]=="x474_plus_3" and r["mode"]=="dry_approach_conditional" and
                 r["hub"]=="B" and r["total_min"]}
    rows=[];audit=[];features=[];losses=[];blocked_segments=[];inputs=[]
    air_notes={}
    for road in ("archived","G209_closed"):
        air_cost={};land_b={}; route_cache={}
        def adjust(state,case,graph,hubs,cfg,weights,blocked,scenario_screen):
            if not blocked_segments:
                ids=graph["ids"]
                for i in np.flatnonzero(g209(graph)):
                    left,right=graph["edges"][i]
                    blocked_segments.append(dict(way=graph["roads"][i]["way"],u=ids[left],v=ids[right]))
            b=b_links.get((state,case))
            land_b[state,case]=np.inf
            if b:
                old_transform,dry,_,_,_,_=prior_screen[case]
                g=road_graph(graph,case,blocked,weights,old_transform,dry,[])
                end=graph["ids"].index(B_HANDOFF)
                distance=dijkstra(g,indices=hubs[1],limit=45)[end]
                land_b[state,case]=distance+float(b["connector_m"])*.06/cfg["assumed_connector_speed_kmh"]
                if road=="archived":
                    np.testing.assert_allclose(land_b[state,case],float(b["total_min"]),atol=1e-9)
            minutes=np.full(4,np.inf)
            for h in (0,2):
                key=h
                if key not in route_cache:
                    hub=graph["xy"][hubs[h]]
                    dist=np.linalg.norm(xy-hub,axis=1)
                    candidates=np.flatnonzero((dist<=150)&(field_buffer.ravel()>=20))
                    launch=None
                    for j in sorted(candidates,key=lambda j:(dist[j],-field_buffer.ravel()[j])):
                        rr,cc=xy_cells(transform,np.linspace(hub,xy[j],max(2,int(np.ceil(dist[j]/2.5))+1)))
                        if in_raster(rr,cc,common.shape).all() and common[rr,cc].all():
                            launch=int(j); break
                    route_cache[key]=(hub,launch)
                hub,j=route_cache[key]
                if j is None:
                    continue
                carry=float(np.linalg.norm(xy[j]-hub))
                span=float(np.linalg.norm(xy[j]-receiver))
                est=carry*.06/4 + span*.06/AIR_KMH + SETUP_MIN
                if span<=AIR_MAX_M and est<=cfg["minutes_one_way_limit"] and not (state=="A_cut" and h==0):
                    minutes[h]=est
                if case=="strict" and state=="AB_ready":
                    lx,ly=TO_LL.transform(*xy[j]); rx,ry=TO_LL.transform(*receiver)
                    row=dict(road=road,hub="ABC"[h],origin_node=graph["ids"][hubs[h]],flight_m=span,
                             carry_m=carry,estimated_min=est,launch_lon=lx,launch_lat=ly,
                             receive_lon=rx,receive_lat=ry,receiver_cells=n_rx,worldcover_class=rx_class,
                             field_verified=False)
                    audit.append(row)
                    if np.isfinite(minutes[h]):
                        features.append(geom_feature([hub,xy[j]],"uav_carry",row))
                        features.append(geom_feature([xy[j],receiver],"uav_transfer",row))
            air_cost[state,case]=minutes

        def evaluate(state,label,data,od,stock,cfg,base_routes,independent,vessel):
            index={k:next(i for i,r in enumerate(data[k]["units"]) if r["unit_id"]==GRID) for k in CASES}
            base={k:od[k].copy() for k in CASES}
            for k,i in index.items():
                base[k][:,i]=independent[state,k]
                base[k][1,i]=land_b[state,k]
            for c_banks in ("ready","not_ready"):
                dry_solution=None
                for mode,cap in [("land",0),("boat",75),*(("air",q) for q in AIR_CAPS)]:
                    costs={k:base[k].copy() for k in CASES}
                    targets={}
                    bounds={k:np.zeros_like(data[k]["demand"]) for k in CASES}
                    caps={}; arc_mark={}
                    for k,i in index.items():
                        land=costs[k][:,i]<=45
                        hybrid=np.full(4,np.inf)
                        if mode=="boat":
                            hybrid[0]=vessel[state,k,"nominal"][0]
                            if c_banks=="ready":
                                hybrid[2]=vessel[state,k,"ready_transfer"][2]
                        elif mode=="air":
                            hybrid=air_cost[state,k]
                        used=(hybrid<=45)&~land
                        costs[k][used,i]=hybrid[used]
                        mask=np.zeros(costs[k].shape,dtype=bool)
                        mask[used,i]=True
                        caps[k]=[(mask,cap)]
                        arc_mark[k]=used
                        targets[k]=float(min(data[k]["demand"][i],stock[land].sum()+min(cap,stock[used].sum())))
                        bounds[k][i]=targets[k]
                    signature=(state,label["policy"],mode,cap if mode!="land" else 0,
                               tuple(tuple(costs[k][:,index[k]]) for k in CASES))
                    if signature in air_notes:
                        ans,ship=air_notes[signature]
                    else:
                        ans,ship=optimize(data,costs,stock,dict.fromkeys(CASES,0),cfg,temporary_capacity=500,
                                         grid_floors=bounds,flow_caps=caps if mode!="land" else None,include_flows=True)
                        air_notes[signature]=ans,ship
                    if dry_solution is None:
                        dry_solution=ans,{(r["scenario"],r["unit_id"]):r["delivered"] for r in ship}
                    for k,i in index.items():
                        metric=ans["scenarios"][k]
                        mark=dict(road=road,AB_state=state,C_banks=c_banks,scenario=k,mode=mode,capacity=cap,**label)
                        value=next(r["delivered"] for r in ship if r["scenario"]==k and r["unit_id"]==GRID)
                        special=sum(r["rations"] for r in ans["shipments"] if r["scenario"]==k and
                                    r["target_index"]==i and arc_mark[k][r["site_index"]])
                        assert abs(value-targets[k])<1e-5 and special<=cap+1e-5 and sum(stock)==500
                        rows.append(dict(**mark,grid_delivered=value,transfer_delivered=special,
                                         total_delivered=metric["delivered"],top10_coverage=metric["top10_coverage"],
                                         gap=metric["gap"],worst_gap=ans["worst_gap_rations"],
                                         delta_worst_gap=ans["worst_gap_rations"]-dry_solution[0]["worst_gap_rations"]))
                        for r in ship:
                            if r["scenario"]!=k or r["unit_id"]==GRID:
                                continue
                            diff=dry_solution[1][k,r["unit_id"]]-r["delivered"]
                            if diff>.005:
                                losses.append(dict(**mark,unit_id=r["unit_id"],reduction=diff))
        air_notes.clear()
        source,boat_paths=boat_replay(root,out,external_evaluate=evaluate,external_routes=adjust,
                                     extra_block=g209 if road=="G209_closed" else None)
        inputs.extend(source)
        for f in boat_paths:
            f["properties"]["road"]=road
            if f["properties"]["profile"] in ("nominal","ready_transfer"):
                features.append(f)

    out.mkdir(parents=True,exist_ok=False)
    for name,items in (("outcomes",rows),("sites",audit),("reduced_grids",losses),("G209_edges",blocked_segments)):
        write_csv(out/f"{name}.csv",items)
    (out/"routes.geojson").write_text(json.dumps(dict(type="FeatureCollection",features=features))+"\n",encoding="utf8")
    hashes={}
    for p in dict.fromkeys((*inputs,root/WC,root/WC_METADATA)):
        with p.open("rb") as f:
            hashes[p.relative_to(root).as_posix()]=file_digest(f,"sha256").hexdigest()
    report=dict(rows=len(rows),routes=len(features),receiving_cells=n_rx,G209_edges=len(blocked_segments),
                air_capacities=AIR_CAPS,air_kmh=AIR_KMH,setup_min=SETUP_MIN,
                max_air_m=AIR_MAX_M,field_status="conditional_unverified",input_sha256=hashes)
    (out/"summary.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print({k:v for k,v in report.items() if k!="input_sha256"})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    run(**vars(parser.parse_args()))
