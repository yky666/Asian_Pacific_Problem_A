"""Sweep C stock and X474 access with fixed 500-ration custody."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import rasterio
from scipy.sparse.csgraph import dijkstra

from allocate_a5_scenarios import CASES, adjacency, road_masks, write_csv
from optimize_a5_robust_stock import optimize
from screen_a5_backup_hubs import prepare_replay, route_minutes


DOSES = (0, 50, 100, 125, 133, 134, 150, 175, 200, 250)
ROAD_STATES = ("closed", "confirmed_open")
HUB_STATES = ("AB_ready", "A_cut", "B_cut")
C_STATES = ("received", "no_receipt", "outbound_cut", "early_AB", "early_AB_cut")
SEGMENT_WAY = 488119420
SEGMENT_NODES = ("4804714838", "4804714837")


def prepare_stock_graphs(root):
    paths, cfg, data, _, routing, _ = prepare_replay(root)
    runs = root/"runs"
    pair_path = runs/"a5_expanded_backup_hubs_v1/report.json"
    triple_path = runs/"a5_expanded_third_backup_v3/summary.json"
    pair, triple = [json.loads(p.read_bytes()) for p in (pair_path,triple_path)]
    ids, ll, xy, edges = (routing[k] for k in ("ids","ll","xy","edges"))
    nodes = [ids.index(row["osm_node"]) for row in pair["sites"] if row["site"].startswith("backup_")]
    nodes.append(ids.index(triple["c_osm_node"]))
    i,j = (ids.index(node) for node in SEGMENT_NODES)
    segment = np.flatnonzero(((edges[:,0]==i)&(edges[:,1]==j) | (edges[:,0]==j)&(edges[:,1]==i)) &
                             np.array([r["way"]==SEGMENT_WAY for r in routing["roads"]]))
    assert len(segment)==1 and not routing["failed_edges"][segment[0]]
    segment = int(segment[0])
    assert not np.isin(edges[segment],nodes).any()
    limit,radius = (cfg[k] for k in ("minutes_one_way_limit","last_mile_snap_limit_m"))
    rate = .06/cfg["assumed_connector_speed_kmh"]
    origins = routing["origins"]
    feeders = [origins[0],origins[2]]
    length = np.linalg.norm(xy[i]-xy[j])
    site_cut = {name:(edges==node).any(axis=1) for name,node in zip(("A_cut","B_cut","C_cut"),nodes)}
    matrices, inbound_rows, segment_rows = {}, [], []
    with rasterio.open(paths[1]) as ds:
        frame = ds.read(ds.descriptions.index("domain")+1)==1
        for case in CASES:
            wet = ds.read(ds.descriptions.index(case+"_new")+1)
            flood,unknown = road_masks(xy[[i]],xy[[j]],np.array([length]),wet,ds.transform,frame)
            reasons = routing["closure_reasons"][case]
            segment_rows.append(dict(scenario=case,way=SEGMENT_WAY,node_a=SEGMENT_NODES[0],
                                     node_b=SEGMENT_NODES[1],length_m=length,
                                     wet_fraction=flood[0],unknown_fraction=unknown[0],
                                     original_wet_rule=bool(reasons["wet"][segment]),
                                     original_unknown_rule=bool(reasons["unknown"][segment])))
    nominal = adjacency(len(ids),routing["starts"],routing["ends"],routing["keep"],routing["times"],
                        routing["failed_edges"] | site_cut["A_cut"] | site_cut["B_cut"])
    before = dijkstra(nominal,indices=feeders)[:,nodes[2]]+routing["origin_link"][[0,2]]*rate
    for k,name in enumerate(("west","north")):
        value=before[k]
        inbound_rows.append(dict(network="before_flood",scenario="baseline",AB_state="AB_ready",source=name,
                                 minutes=float(value) if np.isfinite(value) else None,
                                 within_45=bool(value<=limit)))
    for road in ROAD_STATES:
        for ab in HUB_STATES:
            for c_cut in (False, True):
                key=(road,ab,c_cut)
                matrices[key]={}
                for case in CASES:
                    weights,block=routing["road_states"][case]
                    block=block.copy()
                    block[segment]=road=="closed"
                    if ab!="AB_ready":
                        block |= site_cut[ab]
                    if c_cut:
                        block |= site_cut["C_cut"]
                    graph=adjacency(len(ids),routing["starts"],routing["ends"],routing["keep"],weights,block)
                    costs=route_minutes(graph,nodes,data[case],limit,radius,rate)
                    if ab!="AB_ready":
                        costs[HUB_STATES.index(ab)-1]=np.inf
                    if c_cut:
                        costs[2]=np.inf
                    matrices[key][case]=np.vstack((costs,np.full(len(data[case]["units"]),np.inf)))
                    if not c_cut:
                        inbound=dijkstra(graph,indices=feeders)[:,nodes[2]]+routing["origin_link"][[0,2]]*rate
                        for k,origin in enumerate(("west","north")):
                            time=inbound[k]
                            inbound_rows.append(dict(network=road,scenario=case,AB_state=ab,source=origin,
                                                     minutes=float(time) if np.isfinite(time) else None,
                                                     within_45=bool(time<=limit)))

    geometry = (ll, ids, i, j, nodes, length)
    return (*paths, pair_path, triple_path), cfg, data, matrices, inbound_rows, segment_rows, geometry


def run(root, out):
    paths, cfg, data, matrices, inbound_rows, segment_rows, geometry = prepare_stock_graphs(root)
    ll, ids, i, j, nodes, length = geometry
    outputs, summaries, grids = [], [], []
    solved={}
    for road in ROAD_STATES:
        for ab in HUB_STATES:
            for dose in DOSES:
                for c in C_STATES:
                    original = ((500-dose)//2,500-dose-(500-dose)//2,dose)
                    placed = (250,250,0) if c.startswith("early_AB") else original
                    available = list(placed)
                    failed_ab=0
                    if ab!="AB_ready":
                        idx=HUB_STATES.index(ab)-1
                        failed_ab=available[idx]
                        available[idx]=0
                    staging=placed[2] if c=="no_receipt" else 0
                    trapped_c=placed[2] if c=="outbound_cut" else 0
                    if c!="received":
                        available[2]=0
                    fixed=(*available,staging+trapped_c+failed_ab)
                    assert sum(fixed)==cfg["main_supply_equivalents"]==500
                    variant=(road,ab,c in ("outbound_cut","early_AB_cut"))
                    key=variant,fixed
                    if key not in solved:
                        solved[key]=optimize(data,matrices[variant],np.array(fixed),dict.fromkeys(CASES,0),cfg,
                                              temporary_capacity=500)
                    result,rows=solved[key]
                    report=dict(x474=road,AB_state=ab,C_state=c,C_planned=dose,
                                A_placed=placed[0],B_placed=placed[1],C_placed=placed[2],
                                at_staging=staging,trapped_C=trapped_c,trapped_AB=failed_ab)
                    grids.extend(dict(**report,**r) for r in rows)
                    for case,r in result["scenarios"].items():
                        assert r["delivered"]<=sum(available)+1e-5
                        outputs.append(dict(**report,scenario=case,**{k:r[k] for k in
                            ("demand","delivered","coverage","gap","top10_coverage","top10_delivered",
                             "top10_grids_served")}))
                    summaries.append(dict(**report,worst_gap=result["worst_gap_rations"],
                                          min_top10=result["worst_top10_coverage"]))
    out.mkdir(parents=True,exist_ok=False)
    for name,rows in (("scenario_results",outputs),("worst_cases",summaries),("dispatch_by_grid",grids),
                      ("C_ingress_checks",inbound_rows),("X474_segment_samples",segment_rows)):
        write_csv(out/f"{name}.csv",rows)
    hashes={}
    for path in paths:
        with path.open("rb") as f:
            hashes[path.relative_to(root).as_posix()]=file_digest(f,"sha256").hexdigest()
    geometry=dict(type="FeatureCollection",features=[
        dict(type="Feature",properties=dict(site="X474",way=SEGMENT_WAY,node_a=SEGMENT_NODES[0],node_b=SEGMENT_NODES[1]),
             geometry=dict(type="LineString",coordinates=ll[[i,j]].tolist())),
        dict(type="Feature",properties=dict(site="C",osm_node=ids[nodes[2]]),
             geometry=dict(type="Point",coordinates=ll[nodes[2]].tolist()))])
    (out/"anchors.geojson").write_text(json.dumps(geometry)+"\n",encoding="utf8")
    summary=dict(input_sha256=hashes,stock_total=500,doses=DOSES,routes=len(inbound_rows),solve_calls=len(solved),
                 case_rows=len(outputs),grid_rows=len(grids),segment_length_m=length,segment_lonlat=ll[[i,j]].tolist(),
                 C_osm_node=ids[nodes[2]],C_lonlat=ll[nodes[2]].tolist())
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    run(**vars(parser.parse_args()))
