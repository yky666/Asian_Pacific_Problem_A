"""Compare core and wider Hengzhou dispatch with identical 500-ration stocks."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from allocate_a5_scenarios import write_csv
from optimize_a5_robust_stock import CASES, optimize, prepare_problem


def read(path):
    return json.loads(path.read_bytes())


def run(root, out):
    runs = root / "runs"
    water = runs / "a3_hengzhou_expanded_v1/expanded_masks.tif"
    core = runs / "a4_a5_hengzhou_scenarios_v1"
    before = runs / "a5_preposition_sensitivity_v1/summary.json"
    reference = read(before)
    frozen = reference["main_at_origins"]
    args = (
        core / "osm_buffered_graph.json", root / "configs/data/a5_hengzhou_planning_scenarios.json",
        out / "a4_grids_1000m.csv", water, water,
        runs / "a5_reachability_alternatives_v3/summary.json",
        root / "data/raw/worldcover_2021_v200/ESA_WorldCover_10m_2021_v200_N21E108_Map.tif",
        root / "data/raw/a2_environment_v1/Copernicus_DSM_COG_10_N22_00_E109_00_DEM.tif",
    )
    cfg, data, matrix, stress, _, names, *_ = prepare_problem(*args)
    stock = np.array(frozen["stock"])
    assert names == reference["site_order"] and stock.sum() == cfg["main_supply_equivalents"] == 500
    floors = dict.fromkeys(CASES, 0)
    baseline, rows = optimize(data, matrix, stock, floors, cfg)
    adverse, stress_rows = optimize(data, stress, stock, floors, cfg)
    flows = [{**row, "network_rule": rule} for rule, allocation in
             (("wet_closure", rows), ("wet_and_unknown_closure", stress_rows))
             for row in allocation]
    write_csv(out/"expanded_dispatch_by_grid.csv", flows)
    od = []
    for rule, distances in (("wet_closure", matrix), ("wet_and_unknown_closure", stress)):
        for case in CASES:
            model = data[case]
            for j, unit in enumerate(model["units"]):
                od.append({
                    "network_rule": rule, "scenario": case, "unit_id": unit["unit_id"],
                    "supported_demand": model["demand"][j], "priority_score": model["priority"][j],
                    "a4_top10": bool(model["top"][j]),
                    **{site: value if np.isfinite(value) else None
                       for site, value in zip(names, distances[case][:, j], strict=True)},
                })
    write_csv(out/"od_costs_minutes.csv", od)

    with (core/"a4_grids_1000m.csv").open(newline="", encoding="utf-8-sig") as stream:
        original_ranks = list(csv.DictReader(stream))
    coverage = read(runs/"a3_hengzhou_expanded_v1/coverage.json")
    comparisons = []
    for case in CASES:
        original = read(runs/f"a4_s1d_{case}_consensus_exposure_v1/summary.json")
        expanded = read(out/f"a4_s1d_{case}_consensus_exposure_v1/summary.json")
        top = {r["unit_id"] for r in original_ranks
               if r["scenario"] == case and r["priority_rank"] and int(r["priority_rank"]) <= 10}
        overlap = len(top.intersection(data[case]["top10_keys"]))
        for scope, exposure, dispatch in (("core", original, frozen), ("expanded", expanded, baseline)):
            scenario = dispatch["scenarios"][case]
            pop = exposure["scale_checks"]["1000"]
            np.testing.assert_allclose(pop["people_est_on_supported_flood"], scenario["demand"], atol=1e-5)
            if scope == "expanded":
                np.testing.assert_allclose(exposure["valid_area_km2"], coverage["scenarios"][case]["extended"]["valid_km2"], atol=1e-6)
                np.testing.assert_allclose(exposure["flood_area_km2"], coverage["scenarios"][case]["extended"]["new_km2"], atol=1e-6)
            comparisons.append({
                "scenario": case, "scope": scope,
                "supported_people": pop["people_est_on_supported_flood"],
                "road_flood_km": exposure["roads_potentially_exposed_m"]/1000,
                "road_unknown_km": exposure["roads_on_unknown_m"]/1000,
                "flood_without_population_support_km2": pop["flood_area_without_population_support_m2"]/1e6,
                "top10_shared_between_scopes": overlap,
                **{k:scenario[k] for k in ("delivered", "coverage", "top10_coverage", "gap", "unreachable")},
            })
    write_csv(out/"scope_comparison.csv", comparisons)
    fingerprints = {}
    for path in {*args, before}:
        with path.open("rb") as stream:
            fingerprints[path.relative_to(root).as_posix()] = file_digest(stream, "sha256").hexdigest()
    summary = {"stock_by_site": dict(zip(names, stock.tolist(), strict=True)),
               "comparison": comparisons, "expanded": baseline, "unknown_road_stress": adverse,
               "expanded_top10_keys": {case: data[case]["top10_keys"] for case in CASES},
               "input_sha256": fingerprints}
    (out/"scope_comparison.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(comparisons, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "out"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
