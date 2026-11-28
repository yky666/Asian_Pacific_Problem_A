"""Screen and dispatch backup hubs on expanded A5's dual-failure road graph."""
import argparse
import csv
from hashlib import file_digest
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from pyproj import Transformer
import rasterio
from scipy.ndimage import distance_transform_edt
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from allocate_a5_scenarios import CASES, adjacency, graph_records, road_masks, write_csv
from check_a5_reachability_alternatives import route_feature, targets
from optimize_a5_robust_stock import optimize, rank10


PLANS = {
    "east": (0, 350, 0, 150, 0, 0),
    "backup": (0, 0, 0, 0, 250, 250),
    "hybrid": (0, 0, 0, 150, 175, 175),
}
MIN_HUB_SEPARATION = 1000


def capped_service(a, b, demand, batch):
    """Max feasible service upper bound to a target subset with two source caps."""
    return min(2 * batch, float(demand[a | b].sum()),
               batch + float(demand[a].sum()), batch + float(demand[b].sum()))


def prepare_replay(root):
    runs = root / "runs"
    graph_path = runs / "a4_a5_hengzhou_scenarios_v1/osm_buffered_graph.json"
    raster_path = runs / "a3_hengzhou_expanded_v1/expanded_masks.tif"
    ranks_path = runs / "a4_a5_hengzhou_expanded_v1/a4_grids_1000m.csv"
    east_path = runs / "a5_expanded_plans_v1/report.json"
    cfg_path = root / "configs/data/a5_hengzhou_planning_scenarios.json"
    graph, cfg, east = [json.loads(p.read_bytes()) for p in (graph_path, cfg_path, east_path)]
    east = east["eastern_site"]
    with ranks_path.open(newline="", encoding="utf-8-sig") as stream:
        rank_rows = list(csv.DictReader(stream))
    roads, ll, xy, project, edges, start, end, length, starts, ends, keep, times = graph_records(graph)
    ids = list(graph["nodes"])
    local_edges = np.array([not road["class_name"].startswith("motorway") for road in roads])
    local_nodes = np.unique(edges[local_edges])
    tree = cKDTree(xy[local_nodes])
    specs = cfg["supply_road_access_candidates"]
    origin_xy = np.column_stack(project.transform([s["lon"] for s in specs], [s["lat"] for s in specs]))
    origin_link, snapped = tree.query(origin_xy)
    origins = local_nodes[snapped].tolist()
    origins.append(ids.index(str(east["osm_node"])))
    failed = [origins[1], origins[3]]
    failed_edges = np.isin(edges, failed).any(axis=1)
    near_g80 = np.array(["G80" in (r["ref"] or "") for r in roads])
    l, b, r, t = cfg["g80_reported_corridor_proxy_bbox"]
    lon, lat = ll[edges].mean(axis=1).T
    g80 = near_g80 & (lon >= l) & (lon <= r) & (lat >= b) & (lat <= t)
    bridge = np.array([r["bridge"] not in (None, "no") for r in roads])
    limit = cfg["minutes_one_way_limit"]
    snap_limit = cfg["last_mile_snap_limit_m"]
    connector_rate = .06 / cfg["assumed_connector_speed_kmh"]
    base = adjacency(len(xy), starts, ends, keep, times, failed_edges)
    inbound = dijkstra(base, indices=[origins[0], origins[2]], limit=limit)
    inbound += origin_link[[0, 2], None] * connector_rate
    inbound_best = inbound.min(axis=0)
    dry_all = np.ones(len(xy), dtype=bool)
    data, networks, top_dists, cut_counts, road_states = {}, {}, {}, {}, {}
    with rasterio.open(raster_path) as ds:
        band = lambda name: ds.read(ds.descriptions.index(name) + 1)
        frame = band("domain") == 1
        cols, rows = np.floor((~ds.transform) * xy.T).astype(int)
        inside = (rows >= 0) & (rows < ds.height) & (cols >= 0) & (cols < ds.width)
        cell = rows[inside], cols[inside]
        for case in CASES:
            wet = band(f"{case}_new")
            dry = (wet == 0) & (band(f"{case}_w0") == 0) & (band(f"{case}_w1") == 0) & frame
            distance = distance_transform_edt(dry, sampling=(abs(ds.transform.e), ds.transform.a))
            eligible = np.zeros(len(xy), dtype=bool)
            eligible[inside] = distance[cell] >= 30
            history, unknown = road_masks(start, end, length, wet, ds.transform, frame)
            flooded = (history >= cfg["wet_edge_min_hit_share"]) & (
                history * length >= cfg["wet_edge_min_hit_length_m"]) & ~bridge
            unknown_closed = (unknown >= cfg["unknown_edge_stress_share"]) & ~bridge
            blocked = g80 | flooded | unknown_closed | failed_edges
            weight = times * (1 + 2 * history + .5 * unknown)
            stress = adjacency(len(xy), starts, ends, keep, weight, blocked)
            usable = local_edges & ~blocked & (history == 0) & (unknown == 0)
            dry_all &= eligible & np.isin(np.arange(len(xy)), np.unique(edges[usable]))
            networks[case] = stress
            road_states[case] = (weight, blocked)
            cut_counts[case] = {"closed_segments": int(blocked.sum()),
                                "incident_to_failed_sites": int(failed_edges.sum())}
            records = [row for row in rank_rows if row["scenario"] == case]
            units, pop, _, snaps, connector, centers = targets(records, wet, ds.transform, local_nodes, tree,
                                                               include_centers=True)
            rank_set = rank10(records)
            demand = pop * cfg["ration_per_exposed_person"]
            top = np.array([row["unit_id"] in rank_set for row in units])
            data[case] = dict(units=units, demand=demand, top=top, snaps=snaps, connector=connector, centers=centers)
            distance_to_top = dijkstra(stress.T.tocsr(), indices=snaps[top], limit=limit).T
            distance_to_top += connector[top] * connector_rate
            distance_to_top[:, connector[top] > snap_limit] = np.inf
            top_dists[case] = distance_to_top

    paths = (graph_path, raster_path, ranks_path, east_path, cfg_path)
    routing = dict(roads=roads, xy=xy, ll=ll, ids=ids, edges=edges, starts=starts, ends=ends, keep=keep,
                   times=times, failed_edges=failed_edges, origins=origins, origin_link=origin_link,
                   base=base, road_states=road_states, project=project)
    screen = (dry_all, inbound_best, top_dists, cut_counts)
    return paths, cfg, data, networks, routing, screen


def route_minutes(g, nodes, model, limit, snap_limit, connector_rate):
    minutes = dijkstra(g, indices=nodes, limit=limit)[:, model["snaps"]]
    minutes += model["connector"] * connector_rate
    minutes[:, model["connector"] > snap_limit] = np.inf
    return minutes


def run(root, out):
    paths, cfg, data, networks, routing, screen = prepare_replay(root)
    dry_all, inbound_best, top_dists, cut_counts = screen
    xy, ll, ids, origins, origin_link, project = (routing[k] for k in
        ("xy", "ll", "ids", "origins", "origin_link", "project"))
    failed = (origins[1], origins[3])
    specs = cfg["supply_road_access_candidates"]
    limit = cfg["minutes_one_way_limit"]
    snap_limit = cfg["last_mile_snap_limit_m"]
    connector_rate = .06 / cfg["assumed_connector_speed_kmh"]
    pool = np.setdiff1d(np.flatnonzero(dry_all & (inbound_best <= limit)), origins)
    candidates, representatives = [], {}
    for node in pool:
        reachable = [(top_dists[k][node] <= limit) for k in CASES]
        if not any(r.any() for r in reachable):
            continue
        amounts = [float(data[k]["demand"][data[k]["top"]][r].sum()) for k, r in zip(CASES, reachable)]
        quickest = sum(float(top_dists[k][node][r].min()) if r.any() else limit
                       for k, r in zip(CASES, reachable))
        fractions = [v / data[k]["demand"][data[k]["top"]].sum() for k, v in zip(CASES, amounts)]
        score = (min(fractions), sum(fractions), -quickest, -int(ids[node]))
        bucket = tuple(np.floor(xy[node] / MIN_HUB_SEPARATION).astype(int))
        if bucket not in representatives or score > representatives[bucket][0]:
            representatives[bucket] = (score, node)
        candidates.append(dict(osm_node=ids[node], lon=ll[node, 0], lat=ll[node, 1],
                               inbound_baseline_minutes=inbound_best[node],
                               **{k + "_top10_reachable_rations": v for k, v in zip(CASES, amounts)}))
    shortlist = sorted(v[1] for v in representatives.values())

    service = {k: route_minutes(networks[k], shortlist, data[k], limit, snap_limit, connector_rate) <= limit for k in CASES}
    selected = None
    pair_count = 0
    for i, j in combinations(range(len(shortlist)), 2):
        a, b = shortlist[i], shortlist[j]
        if np.linalg.norm(xy[a] - xy[b]) < MIN_HUB_SEPARATION:
            continue
        pair_count += 1
        gaps, priority, solo = [], [], []
        for case in CASES:
            demand, top = data[case]["demand"], data[case]["top"]
            x, y = service[case][[i, j]]
            gaps.append(demand.sum() - capped_service(x, y, demand, 250))
            priority.append(capped_service(x & top, y & top, demand, 250) / demand[top].sum())
            solo.extend([demand[x & top].sum() / demand[top].sum(),
                         demand[y & top].sum() / demand[top].sum()])
        score = (-max(gaps), min(priority), sum(priority), min(solo),
                 -inbound_best[a] - inbound_best[b], -int(ids[a]), -int(ids[b]))
        if selected is None or score > selected[0]:
            selected = (score, a, b)
    if selected is None:
        raise ValueError("No separated backup pair survives the candidate screen")
    _, a, b = selected
    sites = [*origins, a, b]
    names = [s["id"] for s in specs] + ["eastern_temporary", "backup_a", "backup_b"]
    site_rows = [dict(site=name, osm_node=ids[node], lon=ll[node, 0], lat=ll[node, 1],
                      baseline_inbound_minutes=float(inbound_best[node]) if np.isfinite(inbound_best[node]) else None)
                 for name, node in zip(names, sites)]
    costs, predecessors = {}, {}
    for case in CASES:
        g, model = networks[case], data[case]
        costs[case] = route_minutes(g, sites, model, limit, snap_limit, connector_rate)
        costs[case][1] = np.inf
        costs[case][3] = np.inf
        _, predecessors[case] = dijkstra(g, indices=sites, return_predecessors=True, limit=limit)
        approach = dijkstra(g, indices=[origins[0], origins[2]], limit=limit)
        approach += origin_link[[0, 2], None] * connector_rate
        for i, node in enumerate(sites):
            minutes = approach[:, node].min()
            site_rows[i][case + "_stressed_inbound_minutes"] = float(minutes) if minutes <= limit else None
    results, worst, dispatch, features, route_rows = [], [], [], [], []
    inverse = Transformer.from_crs(project.target_crs, project.source_crs, always_xy=True)
    for plan, stock in PLANS.items():
        assert sum(stock) == 500
        outcome, rows = optimize(data, costs, np.array(stock), dict.fromkeys(CASES, 0), cfg,
                                 temporary_capacity=500, include_flows=True)
        blocked_stock = stock[1] + stock[3]
        dispatch.extend(dict(plan=plan, **row) for row in rows)
        worst.append(dict(plan=plan, **dict(zip(names, stock)), outage_stock=blocked_stock,
                          worst_gap=outcome["worst_gap_rations"], worst_top10=outcome["worst_top10_coverage"]))
        for case, row in outcome["scenarios"].items():
            assert row["delivered"] <= 500 - blocked_stock + 1e-5
            results.append(dict(plan=plan, scenario=case, **{key: row[key] for key in
                           ("demand", "delivered", "coverage", "gap", "top10_coverage", "top10_delivered",
                            "top10_grids_served", "top10_grids_fully_served")}))
        for flow in outcome["shipments"]:
            case, si, ti = (flow[k] for k in ("scenario", "site_index", "target_index"))
            model = data[case]
            source, stop = sites[si], int(model["snaps"][ti])
            prev = predecessors[case][si]
            prop = dict(plan=plan, scenario=case, site=names[si], unit_id=model["units"][ti]["unit_id"],
                        rations=flow["rations"], top10=bool(model["top"][ti]),
                        minutes=float(costs[case][si, ti]), connector_m=float(model["connector"][ti]))
            assert prop["minutes"] <= limit and prop["connector_m"] <= snap_limit
            route = route_feature(source, stop, prev, ll, dict(kind="road", **prop))
            node, elapsed, hops = stop, 0., 0
            while node != source:
                previous = prev[node]
                assert previous >= 0 and previous not in failed and node not in failed
                step = networks[case][previous, node]
                assert step > 0
                elapsed += step
                hops += 1
                node = previous
            np.testing.assert_allclose(elapsed + prop["connector_m"] * connector_rate, prop["minutes"], atol=1e-7)
            route_rows.append(dict(**prop, road_hops=hops))
            if route:
                features.append(route)
            features.append({"type": "Feature", "properties": dict(kind="connector", **prop),
                             "geometry": {"type": "LineString", "coordinates":
                                          [ll[stop].tolist(), list(inverse.transform(*model["centers"][ti]))]}})

    out.mkdir(parents=True, exist_ok=False)
    for file, rows in (("candidate_nodes", candidates), ("sites", site_rows), ("scenario_results", results),
                       ("worst_cases", worst), ("dispatch_by_grid", dispatch), ("route_audit", route_rows)):
        write_csv(out / f"{file}.csv", rows)
    (out / "routes.geojson").write_text(json.dumps(dict(type="FeatureCollection", features=features)) + "\n",
                                        encoding="utf-8")
    hashes = {}
    for p in paths:
        with p.open("rb") as stream:
            hashes[p.relative_to(root).as_posix()] = file_digest(stream, "sha256").hexdigest()
    report = dict(input_sha256=hashes, dual_cut_osm_nodes=[ids[n] for n in failed], cut_counts=cut_counts,
                  eligible_nodes_before_top10_screen=len(pool), candidates=len(candidates),
                  shortlist=len(shortlist), screened_pairs=pair_count, separation_m=float(np.linalg.norm(xy[a]-xy[b])),
                  initial_stock=500, sites=site_rows, scenarios=results, worst=worst)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    run(**vars(parser.parse_args()))
