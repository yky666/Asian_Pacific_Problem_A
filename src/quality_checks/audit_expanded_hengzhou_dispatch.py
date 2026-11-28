"""Re-solve the expanded A5 archive and reconcile it with A4 exposure."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"data"))
from optimize_a5_robust_stock import CASES, optimize


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def run(root):
    run_dir = root/"runs/a4_a5_hengzhou_expanded_v1"
    report = json.loads((run_dir/"scope_comparison.json").read_bytes())
    cfg = json.loads((root/"configs/data/a5_hengzhou_planning_scenarios.json").read_bytes())
    inventory = report["stock_by_site"]
    stock = np.array(list(inventory.values()))
    assert stock.sum() == cfg["main_supply_equivalents"] == 500
    rows = read_csv(run_dir/"od_costs_minutes.csv")
    grids = read_csv(run_dir/"a4_grids_1000m.csv")
    delivered = read_csv(run_dir/"expanded_dispatch_by_grid.csv")
    for network, key in (("wet_closure", "expanded"), ("wet_and_unknown_closure", "unknown_road_stress")):
        model, cost = {}, {}
        for case in CASES:
            subset = [row for row in rows if (row["network_rule"], row["scenario"]) == (network, case)]
            exposure = {row["unit_id"]:row for row in grids if row["scenario"] == case}
            top = set(report["expanded_top10_keys"][case])
            assert len(top) == 10 and all(int(exposure[uid]["priority_rank"]) <= 10 for uid in top)
            assert all((row["a4_top10"] == "True") == (row["unit_id"] in top) for row in subset)
            demand = [float(row["supported_demand"]) for row in subset]
            np.testing.assert_allclose(demand, [
                float(exposure[row["unit_id"]]["exposed_population_on_supported_cells_est"])
                *cfg["ration_per_exposed_person"] for row in subset
            ], rtol=0, atol=1e-8)
            model[case] = {"demand": np.array(demand),
                           "top": np.array([row["a4_top10"] == "True" for row in subset]), "units": subset}
            cost[case] = np.array([[float(row[site]) if row[site] else np.inf for row in subset]
                                   for site in inventory])
        rerun, _ = optimize(model, cost, stock, dict.fromkeys(CASES, 0), cfg)
        for case in CASES:
            expected = report[key]["scenarios"][case]
            saved = [row for row in delivered if (row["network_rule"], row["scenario"]) == (network, case)]
            assert len(saved) == len(model[case]["units"])
            np.testing.assert_allclose(sum(float(row["delivered"]) for row in saved), expected["delivered"], atol=2e-6)
            for field in ("demand", "delivered", "coverage", "top10_coverage", "gap", "unreachable"):
                np.testing.assert_allclose(rerun["scenarios"][case][field], expected[field], atol=1e-5)
    print(f"Verified 500 rations, three scenarios on two travel graphs and {len(delivered)} grid dispatch rows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
