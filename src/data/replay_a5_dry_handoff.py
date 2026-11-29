"""Screen dry last-mile handoffs and replay conditional relief at grid 331_2533."""
import argparse
from collections import defaultdict
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from pyproj import Transformer
import rasterio
from rasterio.transform import array_bounds
from rasterio.windows import from_bounds
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from allocate_a5_scenarios import CASES, adjacency, write_csv
from check_a5_reachability_alternatives import route_feature
from optimize_a5_robust_stock import optimize
from replay_a5_extra_segments import FIVE, SEVEN, inventory
from replay_a5_grid6_floor import GRID, LEVELS
from replay_a5_restoration_stock import run as replay


def screen(root, bounds=(330000,2532000,333000,2535000)):
    """Build 4-neighbor paths to screened dry cells inside the target grid."""
    raster=root/"runs/a3_hengzhou_expanded_v1/expanded_masks.tif"
    result={}
    with rasterio.open(raster) as ds:
        window=from_bounds(*bounds,ds.transform).round_offsets().round_lengths()
        transform=ds.window_transform(window)
        band=lambda name: ds.read(ds.descriptions.index(name)+1,window=window)
        domain=band("domain")==1
        for k in CASES:
            dry=domain & (band(k+"_new")==0)&(band(k+"_w0")==0)&(band(k+"_w1")==0)
            distance=distance_transform_edt(dry,sampling=10)
            rr,cc=np.indices(dry.shape)
            x,y=transform*(cc+.5,rr+.5)
            terminal=(distance>=20)&(x>=331030)&(x<=331970)&(y>=2533030)&(y<=2533970)
            flat=np.arange(dry.size).reshape(dry.shape)
            horizontal=dry[:,:-1]&dry[:,1:]
            vertical=dry[:-1,:]&dry[1:,:]
            u=np.r_[flat[:,:-1][horizontal],flat[:-1,:][vertical]]
            v=np.r_[flat[:,1:][horizontal],flat[1:,:][vertical]]
            roads=csr_matrix((np.full(len(u)*2,10.),(np.r_[u,v],np.r_[v,u])),shape=(dry.size,dry.size))
            if terminal.any():
                length,previous,_=dijkstra(roads,indices=flat[terminal],min_only=True,
                                           return_predecessors=True,limit=800)
            else:
                length=np.full(dry.size,np.inf)
                previous=np.full(dry.size,-9999,dtype=int)
            result[k]=(transform,dry,distance,terminal,length,previous)
    return raster,result


def run(root,out):
    raster,screens=screen(root)
    diagnostics,features,rows,reductions=[],[],[],[]
    alternatives={}
    inverse=Transformer.from_crs(32649,4326,always_xy=True)

    def adjust(plan,state,case,g,od,graph,hubs,model,cfg,weights,blocked):
        for mode in ("dry_handoff_conditional", "dry_approach_conditional"):
            route_handoff(plan,state,case,g,graph,hubs,cfg,weights,blocked,mode)

    def route_handoff(plan,state,case,g,graph,hubs,cfg,weights,blocked,mode):
        if plan not in (FIVE,SEVEN):
            return
        transform,dry,clear,terminal,length,pred=screens[case]
        xy=graph["xy"]; ids=graph["ids"]
        c,r=np.floor((~transform)*xy.T).astype(int)
        inside=np.flatnonzero((r>=0)&(r<dry.shape[0])&(c>=0)&(c<dry.shape[1]))
        cells=r[inside]*dry.shape[1]+c[inside]
        # Handoffs must be mapped local-road nodes, near the target grid and in dry cells.
        roads=np.array([not e["class_name"].startswith("motorway") for e in graph["roads"]])
        local=np.unique(graph["edges"][roads])
        cxy=np.column_stack(transform*(c[inside]+.5,r[inside]+.5))
        last=length[cells]+np.linalg.norm(cxy-xy[inside],axis=1)
        offset=np.maximum(0,np.maximum(np.array([331000,2533000])-xy[inside],xy[inside]-[332000,2534000]))
        take=(last<=800)&(clear[r[inside],c[inside]]>=10)&np.isin(inside,local)&(np.linalg.norm(offset,axis=1)<=800)
        nodes=inside[take]; dist=last[take]
        reasons=graph["closure_reasons"][case]
        closed=blocked.copy()
        if mode=="dry_approach_conditional":
            closed |= reasons["wet"] | reasons["unknown"]
            starts,ends=xy[graph["edges"]].transpose((1,0,2))
            west,south,east,north=array_bounds(*dry.shape,transform)
            intersects=((np.maximum(starts,ends)>=[west,south])&
                        (np.minimum(starts,ends)<=[east,north])).all(axis=1)
            for edge in np.flatnonzero(intersects & ~closed):
                samples=max(2,int(np.ceil(np.linalg.norm(ends[edge]-starts[edge])/5))+1)
                dots=np.linspace(starts[edge],ends[edge],samples)
                cols,rr=np.floor((~transform)*dots.T).astype(int)
                local_samples=(rr>=0)&(rr<dry.shape[0])&(cols>=0)&(cols<dry.shape[1])
                closed[edge]=not dry[rr[local_samples],cols[local_samples]].all()
            g=adjacency(len(ids),graph["starts"],graph["ends"],graph["keep"],weights,closed)
        dist_to,previous=dijkstra(g,indices=hubs,return_predecessors=True)
        values=np.full(4,np.inf)
        for h,hub in enumerate(hubs):
            dead=(state=="A_cut" and h==0) or (state=="B_cut" and h==1)
            totals=dist_to[h,nodes]+dist*(.06/cfg["assumed_connector_speed_kmh"])
            valid=np.flatnonzero(totals<=cfg["minutes_one_way_limit"]) if not dead else np.array([],dtype=int)
            reachable=totals[np.isfinite(totals)] if not dead else np.array([])
            prop=dict(road_plan=plan,AB_state=state,scenario=case,hub="ABC"[h],mode=mode,
                      candidate_nodes=len(nodes),network_reachable=len(reachable),eligible_handoffs=len(valid),
                      fastest_min=float(reachable.min()) if len(reachable) else None,
                      dry_terminal_cells=int(terminal.sum()),
                      osm_node="",road_min=None,connector_m=None,total_min=None,road_uses_modeled_wet_edge=None)
            if valid.size:
                j=int(valid[np.argmin(totals[valid])]); node=int(nodes[j])
                values[h]=totals[j]
                path_idx=int(r[node])*dry.shape[1]+int(c[node])
                path=[xy[node].tolist()]
                while path_idx>=0:
                    row,col=divmod(path_idx,dry.shape[1])
                    px,py=transform*(col+.5,row+.5)
                    path.append([px,py])
                    path_idx=int(pred[path_idx])
                # Audit the reconstructed points, including the mapped road-node cell.
                pc,pr=np.floor((~transform)*np.array(path).T).astype(int)
                assert np.all(dry[pr,pc]) and terminal[pr[-1],pc[-1]]
                prop.update(osm_node=ids[node],road_min=float(dist_to[h,node]),connector_m=float(dist[j]),
                            total_min=float(values[h]))
                edge_lookup=defaultdict(list)
                for edge_idx,(u,v) in enumerate(graph["edges"]):
                    if not closed[edge_idx] and graph["keep"][edge_idx]: edge_lookup[int(u),int(v)].append(edge_idx)
                    if not closed[edge_idx] and graph["keep"][edge_idx+len(graph["edges"])]: edge_lookup[int(v),int(u)].append(edge_idx)
                current=node
                reopened=False
                while current!=hub:
                    parent=int(previous[h,current])
                    candidates=edge_lookup[parent,current]
                    reopened |= any(reasons["wet"][ix] and abs(weights[ix]-g[parent,current])<1e-9 for ix in candidates)
                    current=parent
                prop["road_uses_modeled_wet_edge"]=bool(reopened)
                f=route_feature(hub,node,previous[h],graph["ll"],dict(kind="conditional_road",**prop))
                if f:features.append(f)
                lon,lat=inverse.transform(*np.array(path).T)
                features.append(dict(type="Feature",properties=dict(kind="screened_connector",**prop),
                    geometry=dict(type="LineString",coordinates=list(zip(lon.tolist(),lat.tolist())))))
            diagnostics.append(prop)
        alternatives[plan,state,case,mode]=values

    def evaluate(plan,state,label,data,od,stock,cfg):
        if plan not in (FIVE,SEVEN):
            return
        index={k:next(i for i,r in enumerate(data[k]["units"]) if r["unit_id"]==GRID) for k in CASES}
        base_costs={k:od[k].copy() for k in CASES}
        for k in CASES: base_costs[k][:,index[k]]=np.inf
        base,grids=optimize(data,base_costs,stock,dict.fromkeys(CASES,0),cfg,temporary_capacity=500)
        base_grid={(r["scenario"],r["unit_id"]):r["delivered"] for r in grids}
        for mode in ("unverified_connector","dry_handoff_conditional","dry_approach_conditional"):
            costs={k:base_costs[k].copy() for k in CASES}
            if mode!="unverified_connector":
                for k in CASES: costs[k][:,index[k]]=alternatives[plan,state,k,mode]
            cap={k:min(data[k]["demand"][index[k]],sum(stock[costs[k][:,index[k]]<=cfg["minutes_one_way_limit"]]))
                 for k in CASES}
            cache={}
            for level in LEVELS:
                ask={k:float(level) if level!="full" else data[k]["demand"][index[k]] for k in CASES}
                floors=tuple(min(ask[k],cap[k]) for k in CASES)
                if floors not in cache:
                    if not any(floors): cache[floors]=base,grids
                    else:
                        minimum={k:np.zeros(len(data[k]["units"])) for k in CASES}
                        for k,q in zip(CASES,floors):minimum[k][index[k]]=q
                        cache[floors]=optimize(data,costs,stock,dict.fromkeys(CASES,0),cfg,
                                              temporary_capacity=500,grid_floors=minimum)
                ans,shipment=cache[floors]
                group=defaultdict(list)
                for v in shipment: group[v["scenario"]].append(v)
                for k,f in zip(CASES,floors):
                    stock_label=dict(plan=plan,AB_state=state,mode=mode,level=level,scenario=k,**label)
                    target=next(v["delivered"] for v in group[k] if v["unit_id"]==GRID)
                    assert target>=f-1e-5 and ans["scenarios"][k]["delivered"]<=stock[:3].sum()+1e-5
                    for v in group[k]:
                        before=base_grid[k,v["unit_id"]]
                        if v["unit_id"]!=GRID and before-v["delivered"]>.005:
                            reductions.append(dict(**stock_label,unit_id=v["unit_id"],before=before,
                                                   after=v["delivered"],reduction=before-v["delivered"]))
                    rows.append(dict(**stock_label,requested=ask[k],attainable=cap[k],target_delivered=target,
                        feasible=ask[k]<=cap[k]+1e-6,total_delivered=ans["scenarios"][k]["delivered"],
                        top10_coverage=ans["scenarios"][k]["top10_coverage"],
                        gap=ans["scenarios"][k]["gap"],worst_gap=ans["worst_gap_rations"],
                        worst_gap_delta=ans["worst_gap_rations"]-base["worst_gap_rations"]))

    def stocks():
        for row in inventory():
            if row["policy"].split("_")[1]=="0":
                yield row
    inputs,*_=replay(root,out,inventory_factory=stocks,baseline_only=False,evaluate=evaluate,adjust_costs=adjust)
    out.mkdir(parents=True,exist_ok=False)
    for name,records in (("outcomes",rows),("handoffs",diagnostics),("reduced_grids",reductions)):
        if records: write_csv(out/f"{name}.csv",records)
    (out/"routes.geojson").write_text(json.dumps(dict(type="FeatureCollection",features=features))+"\n",encoding="utf8")
    hashes={}
    for p in dict.fromkeys((*inputs,raster)):
        with p.open("rb") as f: hashes[p.relative_to(root).as_posix()]=file_digest(f,"sha256").hexdigest()
    result=dict(rows=len(rows),handoff_rows=len(diagnostics),reduced_rows=len(reductions),features=len(features),
                input_sha256=hashes,field_passability="unverified",field_depth="unknown")
    (out/"summary.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(result)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    run(**vars(p.parse_args()))
