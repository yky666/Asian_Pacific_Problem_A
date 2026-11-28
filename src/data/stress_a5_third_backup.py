"""Diagnose the central priority gap and screen a third independent A5 hub."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from pyproj import Transformer
import rasterio
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from allocate_a5_scenarios import CASES, adjacency, write_csv
from check_a5_reachability_alternatives import route_feature
from optimize_a5_robust_stock import optimize
from screen_a5_backup_hubs import prepare_replay, route_minutes


SPLITS = ((200, 200, 100), (175, 175, 150), (167, 167, 166), (150, 175, 175),
          (175, 150, 175), (150, 150, 200))
STATES = ("ready", "A_cut", "B_cut", "C_cut")
PENALTY = 1_000_000.0


def capacity_envelope(reach, demand, stock):
    """Two-source max flow from the inventory caps and the reachable demand sets."""
    a, b = reach
    return min(sum(stock), demand[a | b].sum(), stock[0] + demand[b].sum(), stock[1] + demand[a].sum())


def run(root, out):
    inputs, cfg, data, dual, route, screen = prepare_replay(root)
    reference_path = root/"runs/a5_expanded_backup_hubs_v1/report.json"
    reference = json.loads(reference_path.read_bytes())
    ids, ll, xy, edges = (route[k] for k in ("ids", "ll", "xy", "edges"))
    a, b = [ids.index(row["osm_node"]) for row in reference["sites"] if row["site"].startswith("backup_")]
    limit = cfg["minutes_one_way_limit"]
    radius = cfg["last_mile_snap_limit_m"]
    rate = .06 / cfg["assumed_connector_speed_kmh"]
    origins = route["origins"]
    cut_a, cut_b = (np.any(edges == node, axis=1) for node in (a, b))

    def network(cost, blocked):
        return adjacency(len(ll), route["starts"], route["ends"], route["keep"], cost, blocked)

    def get_graph(case, state, third=None):
        weight, blocked = route["road_states"][case]
        if state == "A_cut":
            return network(weight, blocked | cut_a)
        if state == "B_cut":
            return network(weight, blocked | cut_b)
        if state == "C_cut":
            return network(weight, blocked | np.any(edges == third, axis=1))
        return dual[case]

    # Probe the shortest path without a time cutoff, then compare road closures
    # and other graph nodes that could serve as the modeled final handoff.
    central = data["central"]
    weight, blocked = route["road_states"]["central"]
    forced = route["failed_edges"] | cut_a
    stressed = get_graph("central", "A_cut")
    closed = blocked | cut_a
    nominal = network(weight, forced)
    travel, prev = dijkstra(stressed, indices=b, return_predecessors=True)
    nominal_travel = dijkstra(nominal, indices=b)
    weighted, reopen_prev = dijkstra(network(weight + PENALTY * closed, forced), indices=b,
                                     return_predecessors=True)
    local = np.array([not row["class_name"].startswith("motorway") for row in route["roads"]])
    local_nodes = np.unique(edges[local & ~closed])
    tree = cKDTree(xy[local_nodes])
    footprints, diagnostics, features, repair_tests = [], [], [], []
    inverse = Transformer.from_crs(route["project"].target_crs, route["project"].source_crs, always_xy=True)

    def connector_ok(start, end, ds, known, old_water):
        distance = np.linalg.norm(end-start)
        p = start + np.linspace(0, 1, max(2, int(np.ceil(distance/5))+1))[:, None]*(end-start)
        c, r = np.floor((~ds.transform)*p.T).astype(int)
        return (np.all((r>=0)&(r<ds.height)&(c>=0)&(c<ds.width))
                and bool(np.all(known[r,c] & ~old_water[r,c])))

    def path_line(source, stop, predecessor, prop):
        feature = route_feature(source, stop, predecessor, ll, prop)
        if feature:
            features.append(feature)

    def connector_line(stop, center, prop):
        features.append(dict(type="Feature", properties=dict(**prop, geometry_role="conceptual_connector"),
                             geometry=dict(type="LineString",coordinates=[ll[stop].tolist(),
                                           list(inverse.transform(*center))])))

    def finite(value):
        return float(value) if np.isfinite(value) else None

    with rasterio.open(inputs[1]) as ds:
        wet = ds.read(ds.descriptions.index("central_new")+1)
        known = (wet != 255) & (ds.read(ds.descriptions.index("domain")+1)==1)
        old_water = ds.read(ds.descriptions.index("central_w0")+1) == 1
        for i in np.flatnonzero(central["top"]):
            row = central["units"][i]
            center, stop = central["centers"][i], central["snaps"][i]
            connector = central["connector"][i]
            key = dict(unit_id=row["unit_id"], rank=int(row["priority_rank"]))
            reachable = []
            for j in tree.query_ball_point(center, radius):
                node = int(local_nodes[j])
                length = np.linalg.norm(center-xy[node])
                minutes = travel[node]+length*rate
                if minutes <= limit:
                    reachable.append((float(minutes), node, float(length),
                                      connector_ok(xy[node], center, ds, known, old_water)))
            reachable.sort()
            passing = next((item for item in reachable if item[3]), None)
            best = passing or (reachable[0] if reachable else None)
            if connector > radius:
                cause = "nearest_connector_over_limit"
            elif not np.isfinite(nominal_travel[stop]):
                cause = "disconnected_with_forced_cuts_only"
            elif not np.isfinite(travel[stop]):
                cause = "disconnect_after_road_closures"
            elif travel[stop]+connector*rate > limit:
                cause = "over_time_limit"
            else:
                cause = "reachable"
            repair = int(weighted[stop]//PENALTY) if np.isfinite(weighted[stop]) else None
            info = dict(**key, demand=float(central["demand"][i]), nearest_node=ids[stop],
                        nearest_connector_m=float(connector), forced_only_minutes=finite(nominal_travel[stop]+connector*rate),
                        stressed_minutes=finite(travel[stop]+connector*rate), cause=cause,
                        shortest_open_alternates=len(reachable), raster_screened_alternates=sum(r[3] for r in reachable),
                        best_alternate_osm_node=ids[best[1]] if best else None,
                        best_alternate_minutes=best[0] if best else None,
                        alternate_within_60min_1200m=sum(travel[local_nodes[j]]+np.linalg.norm(
                            center-xy[local_nodes[j]])*rate<=60 for j in tree.query_ball_point(center,1200)),
                        min_reopen_segments=repair,
                        min_reopen_route_minutes=finite(weighted[stop]-PENALTY*repair+connector*rate)
                        if repair is not None else None)
            diagnostics.append(info)
            if repair is not None and repair > 0:
                node = int(stop)
                while node != b:
                    previous = int(reopen_prev[node])
                    steps = np.flatnonzero((route["starts"]==previous)&(route["ends"]==node)&route["keep"])
                    steps = steps[~forced[steps % len(edges)]] % len(edges)
                    ix = int(steps[np.argmin(weight[steps]+PENALTY*closed[steps])])
                    if closed[ix]:
                        segment = dict(**key, kind="repair_only", osm_way=route["roads"][ix]["way"],
                                       road_ref=route["roads"][ix]["ref"], node_from=ids[previous], node_to=ids[node],
                                       reason="+".join(name for name,mask in route["closure_reasons"]["central"].items()
                                                       if mask[ix]))
                        if repair == 1:
                            reopening = closed.copy()
                            reopening[ix] = False
                            metric, test_prev = dijkstra(network(weight,reopening),indices=b,return_predecessors=True)
                            duration = metric[stop]+connector*rate
                            test = dict(**key, kind="single_segment_reopen_only", osm_way=route["roads"][ix]["way"],
                                        road_ref=route["roads"][ix]["ref"], road_minutes=finite(metric[stop]),
                                        total_minutes=finite(duration), in_original_limits=bool(duration<=limit and connector<=radius))
                            repair_tests.append(test)
                            if np.isfinite(duration):
                                path_line(b,stop,test_prev,test)
                                connector_line(stop,center,test)
                        footprints.append(segment)
                        features.append(dict(type="Feature", properties=segment,
                                             geometry=dict(type="LineString",coordinates=ll[[previous,node]].tolist())))
                    node = previous
            if best is not None:
                minutes, node, length, screened = best
                prop = dict(**key, kind="B_alternate", minutes=minutes, connector_m=length,
                            raster_screened=screened)
                path_line(b,node,prev,prop)
                connector_line(node,center,prop)

    print("Central B diagnostics:", len(diagnostics), "targets,", len(repair_tests), "single-edge tests", flush=True)

    # Pre-event feeder feasibility excludes both original failures and both
    # current backups. C must fit the earlier three-raster dry-site screen.
    feeder = network(route["times"], route["failed_edges"] | cut_a | cut_b)
    feeder_minutes, feeder_pred = dijkstra(feeder, indices=[origins[0],origins[2]], return_predecessors=True)
    feeder_minutes += route["origin_link"][[0,2],None]*rate
    dry = screen[0]
    pool = np.flatnonzero(dry & (feeder_minutes.min(axis=0)<=limit) &
                         (np.linalg.norm(xy-xy[a],axis=1)>=1000) & (np.linalg.norm(xy-xy[b],axis=1)>=1000))
    top_reachable = route_minutes(stressed,pool,central,limit,radius,rate)[:,central["top"]] <= limit
    pool = pool[top_reachable.any(axis=1)]
    if not pool.size:
        raise ValueError("No independent third hub can reach central top-ten demand under A failure")
    cache = {}
    for state in ("A_cut","B_cut"):
        cache[state] = {case: route_minutes(get_graph(case,state), [b if state=="A_cut" else a,*pool],
                                            data[case],limit,radius,rate)<=limit for case in CASES}
    ranks = []
    for i,node in enumerate(pool,start=1):
        for stock in SPLITS:
            gaps, top_rates, a_central = [], [], 0.
            for state, active_index in (("A_cut",1),("B_cut",0)):
                for case in CASES:
                    d, top = data[case]["demand"],data[case]["top"]
                    reach = cache[state][case][[0,i]]
                    caps = (stock[active_index],stock[2])
                    gaps.append(d.sum()-capacity_envelope(reach,d,caps))
                    fraction = capacity_envelope(reach[:,top],d[top],caps)/d[top].sum()
                    top_rates.append(fraction)
                    if state=="A_cut" and case=="central":
                        a_central = fraction
            ranks.append(((-max(gaps),a_central,min(top_rates),sum(top_rates),
                           -feeder_minutes[:,node].min(),-int(ids[node])),int(node),stock))
    ranks.sort(reverse=True)
    # Recheck a bounded shortlist with each site's full cut, including C.
    shortlist = []
    seen = set()
    for _,node,stock in ranks:
        bucket = tuple(np.floor(xy[node]/1000).astype(int))
        if bucket not in seen:
            shortlist.append(node)
            seen.add(bucket)
        if len(shortlist)==6:
            break

    def solve_plan(nodes, stock, third):
        outcomes, solved, dispatch = [], {}, []
        for state in STATES:
            failed_idx = {"A_cut":0,"B_cut":1,"C_cut":2}.get(state)
            matrices = {case: route_minutes(get_graph(case,state,third), nodes,data[case],limit,radius,rate)
                        for case in CASES}
            if failed_idx is not None and failed_idx<len(nodes):
                for mat in matrices.values():
                    mat[failed_idx] = np.inf
            result, grids = optimize(data,matrices,np.array(stock),dict.fromkeys(CASES,0),cfg,include_flows=True)
            solved[state] = result
            for case,row in result["scenarios"].items():
                outcomes.append(dict(state=state,scenario=case,**{key:row[key] for key in
                    ("gap","delivered","demand","coverage","top10_coverage","top10_delivered","top10_grids_served")}))
            dispatch.extend(dict(state=state,**row) for row in grids)
        return outcomes,solved,dispatch

    def quality(outcomes):
        stressed_rows = [r for r in outcomes if r["state"]!="ready"]
        central_fail = next(r["top10_coverage"] for r in stressed_rows
                            if (r["state"],r["scenario"])==("A_cut","central"))
        return (-round(max(r["gap"] for r in stressed_rows),3), round(central_fail,8),
                round(min(r["top10_coverage"] for r in stressed_rows),8),
                round(sum(r["top10_coverage"] for r in stressed_rows),8))

    selected = None
    tested = []
    for c in shortlist:
        for stock in SPLITS:
            candidate = solve_plan([a,b,c],stock,c)
            score = (*quality(candidate[0]),-int(ids[c]))
            tested.append(dict(osm_node=ids[c],A=stock[0],B=stock[1],C=stock[2],
                               worst_gap=-score[0],A_cut_central_top10=score[1],worst_top10=score[2]))
            if selected is None or score>selected[0]:
                selected = (score,c,stock,candidate)
    _,c,stock,triple = selected
    pair = solve_plan([a,b],(250,250),c)
    source_idx = int(np.argmin(feeder_minutes[:,c]))
    source = [origins[0],origins[2]][source_idx]
    path_line(source,c,feeder_pred[source_idx],dict(kind="C_feeder_baseline",minutes=float(feeder_minutes[source_idx,c])))
    final_sites = (a,b,c)
    for flow in triple[1]["A_cut"]["shipments"]:
        if flow["scenario"]!="central" or not central["top"][flow["target_index"]]:
            continue
        si,ti = flow["site_index"],flow["target_index"]
        node,stop = final_sites[si], central["snaps"][ti]
        distance,p = dijkstra(stressed,indices=node,return_predecessors=True)
        minutes = distance[stop]+central["connector"][ti]*rate
        assert minutes<=limit
        prop = dict(kind="dispatch_A_cut_central",unit_id=central["units"][ti]["unit_id"],
                    rank=int(central["units"][ti]["priority_rank"]),minutes=float(minutes),
                    rations=flow["rations"],hub="ABC"[si])
        path_line(node,stop,p,prop)
        connector_line(stop,central["centers"][ti],prop)

    output = [dict(plan=plan,**row) for plan,raw in (("AB",pair[0]),("ABC",triple[0])) for row in raw]
    dispatch = [dict(plan=plan,**row) for plan,raw in (("AB",pair[2]),("ABC",triple[2])) for row in raw]
    summary = dict(c_osm_node=ids[c],c_lonlat=ll[c].tolist(),c_stock=stock,c_pool_size=len(pool),
                   c_candidates=len(shortlist),stock_trials=len(tested),c_feeder_source=("west","north")[source_idx],
                   c_feeder_minutes=float(feeder_minutes[source_idx,c]),
                   cause_counts={key:sum(r["cause"]==key for r in diagnostics) for key in sorted({r["cause"] for r in diagnostics})},
                   alternate_grids=sum(r["shortest_open_alternates"]>0 for r in diagnostics),
                   screened_alternate_grids=sum(r["raster_screened_alternates"]>0 for r in diagnostics),results=output)
    digests = {}
    for path in (*inputs,reference_path):
        with path.open("rb") as f:
            digests[path.relative_to(root).as_posix()] = file_digest(f,"sha256").hexdigest()
    summary["inputs_sha256"]=digests
    out.mkdir(parents=True,exist_ok=False)
    for name,rows in (("central_B_diagnostics",diagnostics),("repair_only_segments",footprints),
                      ("screen_trials",tested),("scenario_results",output),("dispatch_by_grid",dispatch),
                      ("counterfactual_route_tests",repair_tests)):
        if rows:
            write_csv(out/f"{name}.csv",rows)
    (out/"routes.geojson").write_text(json.dumps(dict(type="FeatureCollection",features=features))+"\n",encoding="utf8")
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    print(json.dumps({k:v for k,v in summary.items() if k!="results"},indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    run(**vars(parser.parse_args()))
