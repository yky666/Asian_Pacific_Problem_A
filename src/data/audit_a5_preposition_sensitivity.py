"""Replay fixed A5 stocks using the existing dispatch model across partial-loss cases."""

import argparse
import hashlib
import json
from math import ceil
from pathlib import Path

import numpy as np

from allocate_a5_scenarios import write_csv
from compare_a5_preposition_fallback import base_stocks
from optimize_a5_robust_stock import CASES, optimize, prepare_problem


def run(inputs, reference, out):
    cfg, data, matrix, _, _, names, *_ = prepare_problem(*inputs)
    staged, reserve, fallback = base_stocks(json.loads(reference.read_bytes()), names)
    temporary = names.index("temporary_2")
    maximum = int(staged[temporary])
    budget = cfg["main_supply_equivalents"]
    sources = fallback - staged
    sources[temporary] = 0
    if budget != 500 or maximum != 150 or sources.sum() != maximum or (sources < 0).any():
        raise ValueError("Stock reference changed")
    active_sources = np.flatnonzero(sources)
    west, east = active_sources
    floors = dict.fromkeys(CASES, 0)
    costs = {
        scenario: np.vstack((values, np.full((1, values.shape[1]), np.inf)))
        for scenario, values in matrix.items()
    }
    main, _ = optimize(data, matrix, reserve, floors, cfg)
    control, control_grid = optimize(data, matrix, fallback, floors, cfg)
    previously_unreachable = {
        (r["scenario"], r["unit_id"]) for r in control_grid if not r["reachable"]
    }
    rows, grids, totals = [], [], []
    cache = {}
    for moved in range(0, maximum + 1, 25):
        for assumed_percent in ((0,) if not moved else (0, 25, 50, 75, 100)):
            lost = ceil(moved * assumed_percent / 100)
            stock = np.append(fallback, lost)
            stock[west] -= moved * sources[west] // maximum
            stock[east] -= moved - (fallback[west] - stock[west])
            stock[temporary] = moved - lost
            if stock.sum() != budget or (stock < 0).any():
                raise ValueError("Physical stock conservation failed")
            # Full loss at the temporary point leaves the same source arcs as
            # the prior full-trap branch. The extra row can never dispatch.
            key = tuple(int(v) for v in stock)
            if key not in cache:
                cache[key] = optimize(data, costs, stock, floors, cfg)
            result, allocation = cache[key]
            meta = dict(prepositioned=moved, assumed_trapped_pct=assumed_percent,
                        trapped=lost, usable_inventory=budget-lost,
                        west_stock=int(stock[west]), southeast_stock=int(stock[east]),
                        temporary_2_stock=int(stock[temporary]))
            for scenario, v in result["scenarios"].items():
                if v["delivered"] > budget-lost+1e-6 or v["used_stock_by_site"][-1] != 0:
                    raise ValueError("Trapped stock dispatched")
                new = [r for r in allocation if r["scenario"] == scenario
                       and (scenario, r["unit_id"]) in previously_unreachable
                       and r["delivered"] > 1e-6]
                row = {k: v[k] for k in ("demand", "delivered", "gap", "coverage",
                    "unreachable", "reachable_grids", "top10_delivered",
                    "top10_supported_demand", "top10_coverage", "top10_grids_fully_served")}
                rows.append(dict(**meta, scenario=scenario, **row,
                    newly_served_grids=len(new),
                    rations_in_newly_served_grids=sum(r["delivered"] for r in new),
                    newly_served_unit_ids="|".join(r["unit_id"] for r in new)))
            grids.extend(dict(**meta, **r) for r in allocation)
            totals.append(dict(**meta, worst_gap=result["worst_gap_rations"],
                worst_top10_coverage=result["worst_top10_coverage"],
                worst_gap_scenario=max(CASES, key=lambda k: result["scenarios"][k]["gap"])))
    hashes = {}
    for p in (*inputs, reference, Path(__file__)):
        with p.open("rb") as f:
            hashes[str(p)] = hashlib.file_digest(f, "sha256").hexdigest()
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out/"scenario_comparison.csv", rows)
    write_csv(out/"dispatch_by_grid.csv", grids)
    write_csv(out/"worst_case_comparison.csv", totals)
    (out/"summary.json").write_text(json.dumps(dict(site_order=names,
        inventory=budget, main_at_origins=main, early_fallback=control,
        combined_cases=len(rows), sensitivity=totals, input_sha256=hashes,
        partial_loss_scope="Remaining temporary stock retains the scenario-specific local graph. An entire failed last-mile connection requires a different road scenario."),
        indent=2), encoding="utf-8")
    print(f"{len(totals)} stock/loss combinations x {len(CASES)} scenarios = {len(rows)} verified dispatches")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs=8, type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("out", type=Path)
    run(**vars(parser.parse_args()))
