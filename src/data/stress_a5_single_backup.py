"""Replay single-hub failures, stock custody and pre-departure redirection."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import dijkstra

from allocate_a5_scenarios import CASES, adjacency, write_csv
from check_a5_reachability_alternatives import route_feature
from optimize_a5_robust_stock import optimize
from screen_a5_backup_hubs import prepare_replay, route_minutes


SPLITS = (150, 200, 225, 250, 275, 300, 350)


def placements(a):
    b = 500 - a
    yield "both_ready", (a, b), 0, 0
    for failed, retained in (("A", b), ("B", a)):
        survivor = lambda stock: (0, stock) if failed == "A" else (stock, 0)
        yield f"{failed}_no_receipt", survivor(retained), 500-retained, 0
        yield f"{failed}_outbound_cut", survivor(retained), 0, 500-retained
        for cap in (300, 500):
            yield f"{failed}_early_cap{cap}", survivor(cap), 500-cap, 0


def run(root, out):
    paths, cfg, data, dual_networks, routing, _ = prepare_replay(root)
    reference_path = root / "runs/a5_expanded_backup_hubs_v1/report.json"
    reference = json.loads(reference_path.read_bytes())
    ids, ll, edges, starts, ends, keep, origins, origin_link = (routing[k] for k in
        ("ids", "ll", "edges", "starts", "ends", "keep", "origins", "origin_link"))
    hubs = [ids.index(row["osm_node"]) for row in reference["sites"] if row["site"].startswith("backup_")]
    limit = cfg["minutes_one_way_limit"]
    radius = cfg["last_mile_snap_limit_m"]
    rate = .06 / cfg["assumed_connector_speed_kmh"]
    sources = [origins[0], origins[2]]
    source_names = ("west", "north")
    feeders, route_features = [], []

    def graph(weights, blocked):
        return adjacency(len(ll), starts, ends, keep, weights, blocked)

    def distance(value):
        return float(value) if np.isfinite(value) else None

    removed = {letter: (edges == node).any(axis=1) for letter, node in zip("AB", hubs)}
    baseline = {letter: graph(routing["times"], routing["failed_edges"] | removed[peer])
                for letter, peer in (("A", "B"), ("B", "A"))}
    variants = {"dual": dual_networks}
    for letter in "AB":
        variants[letter] = {case: graph(weight, blocked | removed[letter])
                            for case, (weight, blocked) in routing["road_states"].items()}

    for letter, peer, node in zip("AB", "BA", hubs):
        for state, network in (("baseline_dual", routing["base"]), ("baseline_peer_cut", baseline[letter]),
                               *((f"{case}_dual", dual_networks[case]) for case in CASES),
                               *((f"{case}_peer_cut", variants[peer][case]) for case in CASES)):
            metrics, prev = dijkstra(network, indices=sources, return_predecessors=True)
            for j, src in enumerate(sources):
                total = metrics[j, node] + origin_link[[0, 2][j]] * rate
                row = dict(hub=letter, source=source_names[j], state=state,
                           minutes=distance(total), within_45=bool(total <= limit))
                feeders.append(row)
                if not np.isfinite(total):
                    continue
                cursor, hops, refs = node, [], []
                while cursor != src:
                    previous = int(prev[j, cursor])
                    assert network[previous, cursor] > 0
                    hops.append((previous, cursor))
                    cursor = previous
                for u, v in hops[::-1]:
                    indices = np.flatnonzero((starts == u) & (ends == v) & keep)
                    way = routing["roads"][indices[0] % len(edges)]
                    ref = way["ref"] or way["name"] or way["class_name"]
                    if not refs or ref != refs[-1]:
                        refs.append(ref)
                assert all(ids[v] not in reference["dual_cut_osm_nodes"] for hop in hops for v in hop)
                row["road_corridors"] = " > ".join(refs)
                row["road_segments"] = len(hops)
                route = route_feature(src, node, prev[j], ll, row.copy())
                if route:
                    route_features.append(route)
    for row in feeders:
        row.setdefault("road_corridors", "")
        row.setdefault("road_segments", 0)
    assert all(any(row["hub"] == letter and row["state"] == "baseline_peer_cut" and row["within_45"]
                   for row in feeders) for letter in "AB")

    costs = {}
    for state, network_by_case in variants.items():
        costs[state] = {}
        for case, network in network_by_case.items():
            hub_routes = route_minutes(network, hubs, data[case], limit, radius, rate)
            costs[state][case] = np.vstack((hub_routes, np.full(len(data[case]["units"]), np.inf)))
    results, summaries, dispatch = [], [], []
    cache = {}
    for split in SPLITS:
        for state, ready, staging, trapped in placements(split):
            variant = state[0] if state.endswith("outbound_cut") or "_early_" in state else "dual"
            fixed = (*ready, staging + trapped)
            assert sum(fixed) == cfg["main_supply_equivalents"] == 500
            key = variant, fixed
            if key not in cache:
                cache[key] = optimize(data, costs[variant], np.array(fixed), dict.fromkeys(CASES, 0), cfg)
            solved, grid = cache[key]
            label = dict(planned_A=split, planned_B=500-split, state=state, available_A=ready[0],
                         available_B=ready[1], at_staging=staging, trapped=trapped)
            summaries.append(dict(**label, worst_gap=solved["worst_gap_rations"],
                                  min_top10=solved["worst_top10_coverage"]))
            for case, row in solved["scenarios"].items():
                assert row["delivered"] <= sum(ready) + 1e-5
                if split == 250 and state == "both_ready":
                    old = next(r for r in reference["scenarios"] if r["plan"] == "backup" and r["scenario"] == case)
                    for metric in ("delivered", "gap", "top10_coverage"):
                        np.testing.assert_allclose(row[metric], old[metric], atol=1e-5, rtol=0)
                results.append(dict(**label, scenario=case, **{k: row[k] for k in
                    ("demand", "delivered", "gap", "coverage", "top10_coverage", "top10_delivered",
                     "top10_grids_served")}))
            dispatch.extend(dict(**label, **row) for row in grid)
    late = [row for row in summaries if row["state"].endswith("outbound_cut")]
    split_comparison = [dict(planned_A=a, planned_B=500-a,
        worst_gap=max(r["worst_gap"] for r in late if r["planned_A"] == a),
        min_top10=min(r["min_top10"] for r in late if r["planned_A"] == a)) for a in SPLITS]
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in (("scenario_results", results), ("worst_cases", summaries), ("dispatch_by_grid", dispatch),
                       ("feeder_routes", feeders), ("split_comparison", split_comparison)):
        write_csv(out / f"{name}.csv", rows)
    (out / "feeder_routes.geojson").write_text(json.dumps(dict(type="FeatureCollection", features=route_features)) +
                                               "\n", encoding="utf-8")
    hashes = {}
    for p in (*paths, reference_path):
        with p.open("rb") as stream:
            hashes[p.relative_to(root).as_posix()] = file_digest(stream, "sha256").hexdigest()
    report = dict(inputs_sha256=hashes, total_stock=500, allocations=len(results), grid_records=len(dispatch),
                  feeder_checks=len(feeders), splits=split_comparison,
                  simulated_incident_road_segments={letter: int(mask.sum()) for letter, mask in removed.items()})
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    run(**vars(parser.parse_args()))
