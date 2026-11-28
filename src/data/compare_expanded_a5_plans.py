"""Explain the expanded west-entrance bottleneck and replay three stock plans."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import rasterio
from scipy.ndimage import distance_transform_edt
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from allocate_a5_scenarios import CASES, adjacency, graph_records, road_masks, write_csv
from check_a5_reachability_alternatives import classify, targets
from optimize_a5_robust_stock import optimize, rank10


def read(path):
    return json.loads(path.read_bytes())


def run(root, out):
    runs = root/"runs"
    scope = runs/"a4_a5_hengzhou_expanded_v1"
    graph_source = runs/"a4_a5_hengzhou_scenarios_v1/osm_buffered_graph.json"
    settings = root/"configs/data/a5_hengzhou_planning_scenarios.json"
    raster = runs/"a3_hengzhou_expanded_v1/expanded_masks.tif"
    a4 = scope/"a4_grids_1000m.csv"
    graph, cfg = read(graph_source), read(settings)
    edge_rows, ll, xy, project, edges, start, end, length, starts, ends, keep, times = graph_records(graph)
    road_ids = np.array(list(graph["nodes"]))
    budget = cfg["main_supply_equivalents"]
    limit, snap_limit, speed = (cfg[k] for k in ("minutes_one_way_limit", "last_mile_snap_limit_m",
                                                  "assumed_connector_speed_kmh"))
    specs = cfg["supply_road_access_candidates"]
    names = [item["id"] for item in specs]
    west = names.index("west_ingress")
    local = np.array([not e["class_name"].startswith("motorway") for e in edge_rows])
    local_nodes = np.unique(edges[local])
    tree = cKDTree(xy[local_nodes])
    positions = np.column_stack(project.transform([s["lon"] for s in specs], [s["lat"] for s in specs]))
    origin_link, snapped = tree.query(positions)
    origins = local_nodes[snapped]
    lon, lat = ll[edges].mean(axis=1).T
    l,b,r,t = cfg["g80_reported_corridor_proxy_bbox"]
    g80 = np.array(["G80" in (e["ref"] or "") for e in edge_rows]) & (lon>=l)&(lon<=r)&(lat>=b)&(lat<=t)
    bridge = np.array([e["bridge"] not in (None,"no") for e in edge_rows])
    with a4.open(newline="", encoding="utf-8-sig") as stream:
        rank_rows = list(csv.DictReader(stream))

    def build_graph(weight, blocked):
        return adjacency(len(xy),starts,ends,keep,weight,blocked)

    data, networks, diagnostics, western_rows = {}, {}, {}, []
    junction = np.ones(len(xy), dtype=bool)
    nominal = build_graph(times, np.zeros(len(edges), dtype=bool))
    nominal_west = dijkstra(nominal, indices=origins[west], directed=True)
    routes_g80 = dijkstra(build_graph(times, g80), indices=origins[west], directed=True)
    with rasterio.open(raster) as ds:
        band = lambda name: ds.read(ds.descriptions.index(name)+1)
        frame = band("domain") == 1
        cols, rows = np.floor((~ds.transform)*xy.T).astype(int)
        inside = (rows>=0)&(rows<ds.height)&(cols>=0)&(cols<ds.width)
        for case in CASES:
            wet = band(f"{case}_new")
            pre, event = band(f"{case}_w0"), band(f"{case}_w1")
            dry = distance_transform_edt((wet==0)&(pre==0)&(event==0))*10
            eligible = np.zeros(len(xy), dtype=bool)
            eligible[inside] = dry[rows[inside], cols[inside]] >= 30
            history, unknown = road_masks(start,end,length,wet,ds.transform,frame)
            affected = (history>=cfg["wet_edge_min_hit_share"]) & (
                history*length>=cfg["wet_edge_min_hit_length_m"]) & ~bridge
            weight = times*(1+2*history+.5*unknown)
            blocked = g80 | affected
            stress_block = blocked | ((unknown>=cfg["unknown_edge_stress_share"]) & ~bridge)
            dry_edge_nodes = np.unique(edges[local & ~stress_block & (history==0) & (unknown==0)])
            junction &= eligible & np.isin(np.arange(len(xy)),dry_edge_nodes)
            actual = build_graph(weight,blocked)
            adverse = build_graph(weight,stress_block)
            networks[case] = (actual,adverse)
            records = [row for row in rank_rows if row["scenario"]==case]
            units,pop,priority,snaps,connector = targets(records,wet,ds.transform,local_nodes,tree)
            d = pop*cfg["ration_per_exposed_person"]
            top = rank10(records)
            data[case] = {"units":units,"demand":d,"priority":priority,"snaps":snaps,
                          "connector":connector,"top":np.array([r["unit_id"] in top for r in units])}
            if case != "broad":
                continue
            after = dijkstra(actual,indices=origins[west],directed=True)
            link = (connector+origin_link[west])*.06/speed
            before_target, after_target = nominal_west[snaps]+link, after[snaps]+link
            exclusive, overlap, western_rows = classify(case,data[case],before_target,after_target,limit,snap_limit)

            def reachable(distance, minutes=limit, radius=snap_limit):
                mask = (distance<=minutes)&(connector<=radius)
                return {"grids":int(mask.sum()),"rations":float(d[mask].sum())}

            diagnostics = {"exclusive":exclusive,"overlap":overlap,
                           "references":{name:reachable(distance) for name,distance in (
                               ("nominal",before_target),("g80_only",routes_g80[snaps]+link),("full",after_target),
                               ("wet_without_g80",dijkstra(build_graph(weight,affected),indices=origins[west])[snaps]+link))},
                           "relaxation_checks":{
                               "60_min":reachable(after_target,minutes=60),
                               "1200_m":reachable(after_target,radius=1200),
                               "60_min_and_1200_m":reachable(after_target,minutes=60,radius=1200),
                           },
                           "west_osm_node": int(road_ids[origins[west]]),
                           "west_lonlat": ll[origins[west]].tolist(),
                           "reachable_graph_nodes": int(np.isfinite(after).sum())}
            linked = np.isfinite(after)
            u,v = edges.T
            frontier = blocked & ((linked[u]&~linked[v]&keep[:len(edges)]) |
                                   (linked[v]&~linked[u]&keep[len(edges):]))
            features, cuts = [], []
            for i in np.flatnonzero(frontier):
                bypass = blocked.copy()
                bypass[i] = False
                reopened = dijkstra(build_graph(weight,bypass),indices=origins[west])[snaps]+link
                row = {"way":edge_rows[i]["way"],"ref":edge_rows[i]["ref"],"name":edge_rows[i]["name"],
                       "node_a":int(road_ids[u[i]]),"node_b":int(road_ids[v[i]]),
                       "length_m":float(length[i]),"wet_sampled_m":float(history[i]*length[i]),
                       "unknown_share":float(unknown[i]),"reason":"G80 proxy" if g80[i] else "wet closure",
                       "eligible_grids_if_only_edge_restored":reachable(reopened)["grids"],
                       "eligible_rations_if_only_edge_restored":reachable(reopened)["rations"]}
                cuts.append(row)
                features.append({"type":"Feature","geometry":{"type":"LineString","coordinates":ll[edges[i]].tolist()},
                                 "properties":row})
            joint = dijkstra(build_graph(weight,blocked & ~frontier),indices=origins[west])[snaps]+link
            diagnostics["all_first_frontier_edges_restored"] = reachable(joint)
            diagnostics["cut_edges"] = sorted(cuts,key=lambda e:(-e["eligible_rations_if_only_edge_restored"],e["way"]))
            first_ways = {e["way"] for e in cuts}
            route_ways = np.array([e["way"] in first_ways for e in edge_rows])
            way_reopened = dijkstra(build_graph(weight,blocked & ~route_ways),indices=origins[west])[snaps]+link
            diagnostics["first_frontier_ways_restored"] = reachable(way_reopened)
            # A large lexicographic penalty finds a path through the fewest closed
            # segments, with model minutes breaking ties. This is a diagnostic.
            penalty = 10000
            reopen_weight = weight + penalty*blocked
            shortest, predecessor = dijkstra(build_graph(reopen_weight,np.zeros(len(edges),bool)),
                                              indices=origins[west], return_predecessors=True)
            viable = (before_target<=limit) & (connector<=snap_limit) & np.isfinite(shortest[snaps])
            viable_indices = np.flatnonzero(viable)
            repair_counts = np.floor(shortest[snaps[viable_indices]]/penalty)
            minimal = viable_indices[repair_counts==repair_counts.min()]
            target_index = int(minimal[np.argmin(shortest[snaps[minimal]]+link[minimal])])
            path = []
            finish = snaps[target_index]
            while finish != origins[west]:
                begin = predecessor[finish]
                assert begin>=0
                hit = np.flatnonzero(((starts==begin)&(ends==finish))&keep)
                i = int(hit[np.argmin(reopen_weight[hit % len(edges)])] % len(edges))
                if blocked[i]:
                    path.append({
                        "way":edge_rows[i]["way"], "ref":edge_rows[i]["ref"], "name":edge_rows[i]["name"],
                        "from_node":int(road_ids[begin]),"to_node":int(road_ids[finish]),
                        "length_m":float(length[i]),"wet_sampled_m":float(history[i]*length[i]),
                        "coordinates":ll[[begin,finish]].tolist()
                    })
                finish = begin
            diagnostics["minimal_repair_example"] = {
                "unit_id":units[target_index]["unit_id"],"min_closed_segments":len(path),
                "minutes_including_connectors_if_reopened":float(shortest[snaps[target_index]]+link[target_index]-len(path)*penalty),
                "segments":path[::-1],
            }
            features.extend({"type":"Feature","geometry":{"type":"LineString","coordinates":edge["coordinates"]},
                             "properties":{**edge,"reason":"minimum-repair example"}}
                            for edge in path)
            cut_geojson = {"type":"FeatureCollection","features":features}

    pool = np.flatnonzero(junction & (ll[:,0]>=109.30))
    pool = np.setdiff1d(pool,origins)
    if not len(pool):
        raise ValueError("No screened east-side junction")
    base, test = {}, {}
    for case in CASES:
        model = data[case]
        link = (origin_link[:,None]+model["connector"][None,:])*.06/speed
        for dest, network in ((base,networks[case][0]),(test,networks[case][1])):
            dest[case] = dijkstra(network,indices=origins,directed=True)[:,model["snaps"]]+link
            dest[case][:,model["connector"]>snap_limit] = np.inf
    selected = {}
    best_score = None
    broad = data["broad"]
    existing = (base["broad"]<=limit).any(axis=0)
    for i in range(0,len(pool),64):
        nodes = pool[i:i+64]
        graph_broad = networks["broad"][0]
        paths = dijkstra(graph_broad,indices=nodes,directed=True)[:,broad["snaps"]]
        paths += broad["connector"][None,:]*.06/speed
        paths[:,broad["connector"]>snap_limit] = np.inf
        for j,node in enumerate(nodes):
            feasible = paths[j]<=limit
            gain = feasible & ~existing
            score = (float(broad["demand"][gain & broad["top"]].sum()),
                     float(broad["demand"][gain].sum()),float(broad["demand"][feasible & broad["top"]].sum()),
                     float(broad["demand"][feasible].sum()),-int(road_ids[node]))
            if best_score is None or score>best_score:
                best_score = score
                selected = {"node":int(node),"osm_node":int(road_ids[node]),"lonlat":ll[node].tolist(),
                            "incremental_broad_top10_demand":score[0],"incremental_broad_demand":score[1],
                            "reachable_broad_top10_demand":score[2],"reachable_broad_demand":score[3]}
    selected["pool_size"] = len(pool)
    east, east_stress = {}, {}
    accesses = {}
    for case in CASES:
        model = data[case]
        node = selected["node"]
        for index,target in enumerate((east,east_stress)):
            g = networks[case][index]
            path = dijkstra(g,indices=node,directed=True)[model["snaps"]]+model["connector"]*.06/speed
            path[model["connector"]>snap_limit] = np.inf
            target[case] = np.vstack(((base,test)[index][case],path))
        back = dijkstra(networks[case][0],indices=origins,directed=True)[:,node]+origin_link*.06/speed
        accesses[case] = [float(t) if np.isfinite(t) else None for t in back]
    selected["incoming_minutes_from_originals"] = accesses

    floors = dict.fromkeys(CASES,0)
    reference = read(scope/"scope_comparison.json")
    existing_stock = [reference["stock_by_site"][n] for n in names]
    records, od, outcomes = [], [], []
    plans = (
        ("current",base,test,existing_stock,names),
        ("origins_rebalanced",base,test,None,names),
        ("east_preposition",east,east_stress,None,names+["eastern_temporary"]),
    )
    for plan,normal,pressure,stock,sites in plans:
        base_run, normal_rows = optimize(data,normal,stock,floors,cfg)
        stress_run, stress_rows = optimize(data,pressure,base_run["stock"],floors,cfg)
        assert sum(base_run["stock"]) == budget == 500 and base_run["stock"] == stress_run["stock"]
        for network,result,rows in (("wet_closure",base_run,normal_rows),("unknown_closed",stress_run,stress_rows)):
            outcomes.append({"plan":plan,"network":network,"stock":dict(zip(sites,result["stock"],strict=True)),
                             **{k:v for k,v in result.items() if k!="stock"}})
            records.extend({"plan":plan,"network":network,**row} for row in rows)
    for network, matrix in (("wet_closure",east),("unknown_closed",east_stress)):
        for case in CASES:
            for j,row in enumerate(data[case]["units"]):
                od.append({"network":network,"scenario":case,"unit_id":row["unit_id"],
                           "supported_demand":data[case]["demand"][j],"a4_top10":data[case]["top"][j],
                           **{n:float(value) if np.isfinite(value) else None
                              for n,value in zip(names+["eastern_temporary"],matrix[case][:,j],strict=True)}})
    for case in CASES:
        for item in ("coverage","top10_coverage","gap"):
            np.testing.assert_allclose(outcomes[0]["scenarios"][case][item],
                                       reference["expanded"]["scenarios"][case][item],atol=1e-5,rtol=0)
    sums = {}
    for p in (graph_source,settings,raster,a4,scope/"scope_comparison.json"):
        with p.open("rb") as f:
            sums[p.relative_to(root).as_posix()] = file_digest(f,"sha256").hexdigest()
    result = {"input_sha256":sums,"west_broad":diagnostics,"eastern_site":selected,
              "frozen_stock_under_pressure":True,"network_unknown_closure_fraction":cfg["unknown_edge_stress_share"],
              "plans":outcomes}
    out.mkdir(parents=True,exist_ok=False)
    (out/"report.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    (out/"west_frontier.geojson").write_text(json.dumps(cut_geojson,indent=2)+"\n",encoding="utf-8")
    write_csv(out/"west_grid_diagnostics.csv",western_rows)
    write_csv(out/"dispatch_by_grid.csv",records)
    write_csv(out/"od_costs.csv",od)
    print(json.dumps({"west":diagnostics,"east":selected,"plans":outcomes},indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root","out"):
        parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))
