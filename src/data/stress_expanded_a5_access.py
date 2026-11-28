"""Stress-test existing expanded A5 allocations with fixed, unrecoverable stock."""
import argparse
import csv
import json
from hashlib import file_digest
from pathlib import Path

import numpy as np

from sweep_expanded_a5_preposition import ACTIVE, CASES, NETWORKS, optimize, write_csv

PLANS = {
    "southeast": (0, 500, 0, 0),
    "mobile": (25, 450, 25, 0),
    "east": (0, 350, 0, 150),
    "mobile_north": (0, 450, 50, 0),
    "mobile_west": (50, 450, 0, 0),
}
OUTAGES = {"normal": (), "southeast_blocked": (1,), "east_last_mile": (3,), "both": (1, 3)}
METRICS = ("demand", "delivered", "coverage", "gap", "top10_coverage", "top10_delivered",
           "reachable_grids", "top10_grids_fully_served")


def run(root, out):
    od_path = root / "runs/a5_expanded_plans_v1/od_costs.csv"
    reference_path = od_path.with_name("report.json")
    cfg_path = root / "configs/data/a5_hengzhou_planning_scenarios.json"
    cfg = json.loads(cfg_path.read_bytes())
    reference = json.loads(reference_path.read_bytes())
    with od_path.open(newline="", encoding="utf-8") as stream:
        od = list(csv.DictReader(stream))

    results, worst, dispatch = [], [], []
    for network in NETWORKS:
        data, base = {}, {}
        for case in CASES:
            rows = [row for row in od if (row["network"], row["scenario"]) == (network, case)]
            data[case] = {"units": rows, "demand": np.array([float(row["supported_demand"]) for row in rows]),
                          "top": np.array([row["a4_top10"] == "True" for row in rows])}
            base[case] = np.array([[float(row[site]) if row[site] else np.inf for row in rows]
                                   for site in ACTIVE])

        for state, blocked in OUTAGES.items():
            costs = {case: matrix.copy() for case, matrix in base.items()}
            for matrix in costs.values():
                matrix[list(blocked), :] = np.inf
            for plan, stock in PLANS.items():
                assert sum(stock) == cfg["main_supply_equivalents"] == 500
                inaccessible = sum(stock[index] for index in blocked)
                label = {"network": network, "outage": state, "plan": plan,
                         **dict(zip(ACTIVE, stock)), "outage_stock": inaccessible}
                result, assigned = optimize(data, costs, np.array(stock), dict.fromkeys(CASES, 0), cfg)
                for case in CASES:
                    row = result["scenarios"][case]
                    assert row["delivered"] <= 500 - inaccessible + 1e-5
                    assert all(row["used_stock_by_site"][index] < 1e-5 for index in blocked)
                    if state == "normal" and plan in ("southeast", "east"):
                        key = {"southeast": "origins_rebalanced", "east": "east_preposition"}[plan]
                        expected = next(entry["scenarios"][case] for entry in reference["plans"]
                                        if (entry["network"], entry["plan"]) == (network, key))
                        for metric in ("delivered", "gap", "top10_coverage"):
                            np.testing.assert_allclose(row[metric], expected[metric], atol=1e-5, rtol=0)
                    results.append({**label, "scenario": case, **{metric: row[metric] for metric in METRICS}})
                worst.append({**label, "worst_gap": result["worst_gap_rations"],
                              "worst_top10": result["worst_top10_coverage"]})
                dispatch.extend({**label, **row} for row in assigned)

    out.mkdir(parents=True, exist_ok=False)
    for name, records in (("scenario_results", results), ("worst_cases", worst), ("dispatch_by_grid", dispatch)):
        write_csv(out / f"{name}.csv", records)
    digests = {}
    for path in (od_path, reference_path, cfg_path):
        with path.open("rb") as stream:
            digests[path.relative_to(root).as_posix()] = file_digest(stream, "sha256").hexdigest()
    summary = {"inputs_sha256": digests, "plans": {key: dict(zip(ACTIVE, stock)) for key, stock in PLANS.items()},
               "blocked_origins": {key: [ACTIVE[index] for index in blocked] for key, blocked in OUTAGES.items()},
               "total_stock": 500, "scenario_rows": len(results), "outage_plan_rows": len(worst),
               "dispatch_rows": len(dispatch)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    run(**vars(parser.parse_args()))
