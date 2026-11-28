"""Verify archived results, regenerate manuscript tables, and emit provenance."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import rasterio


CASES = ("strict", "central", "broad")


def audit(root):
    sources = set()

    def read(path):
        sources.add(path)
        return json.loads((root / path).read_text(encoding="utf-8"))

    def rows(path):
        sources.add(path)
        with (root / path).open(newline="", encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    def digest(path):
        with (root / path).open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    def eq(got, expected, atol=1e-6):
        if not np.isclose(got, expected, rtol=0, atol=atol):
            raise ValueError(f"Observed {got!r}, expected {expected!r}, tolerance {atol}")

    split = Path("data/meta/a1_preparation_v1/candidate_A_within_regions.csv")
    sources.add(split)
    split_hash = digest(split)
    a1 = read("runs/a1_raster_reaudit_v1/summary.json")
    assert a1["audited_input_sha256"]["split"] == split_hash
    assert not a1["split"]["violations"] and a1["split"]["buffer_m"] == 2000
    a1rows = rows("runs/a1_raster_reaudit_v1/per_tile_metrics.csv")
    for name, model in a1["metrics"]["test"].items():
        test = [r for r in a1rows if r["split"] == "test" and r["model"] == name]
        assert len({r["sample_id"] for r in test}) == len(test) == 164
        for key in ("fp_m2", "fn_m2", "label_m2", "prediction_m2", "signed_error_m2"):
            eq(sum(float(r[key]) for r in test), model[key])
        total_abs = sum(float(r["absolute_error_m2"]) for r in test)
        eq(total_abs / 164, model["mae_per_tile_m2"])
        eq(total_abs / model["label_m2"], model["wape"])
        eq(model["fp_m2"] - model["fn_m2"], model["signed_error_m2"])
        eq(model["tp"] / (model["tp"] + model["fp"] + model["fn"]), model["iou"])
        model["pixel_accuracy"] = 1 - (model["fp"] + model["fn"]) / sum(int(r["valid_px"]) for r in test)

    frozen = read("runs/a2_ai_research_v1/frozen_before_candidate_test.json")
    comparison = read("runs/a2_geoid_pipeline_v1/paired_comparison.json")
    registration = read("runs/a2_geoid_pipeline_v1/comparison_manifest.json")
    original = next(r for r in rows("runs/a2_ai_research_v1/candidate_test_metrics.csv") if r["arm"] == "p1")
    p1_hashes = set()
    replay_scenarios = {
        "p1_quantiles_0.30", "p1_log_linear_0.30",
        "p1_quantiles_0.50", "p1_log_linear_0.50",
    }
    for name in ("a3_hengzhou_frozen_pilot_v1", "a3_airsat_replay_v1"):
        event = read(f"runs/{name}/report.json")
        assert event["prior_sha256"] == frozen["prior_sha256"]
        p1_hashes.add(event["model_sha256"]["p1"])
        for case in replay_scenarios:
            eq(event["scenarios"][case]["frozen_cutoff"], frozen["thresholds"]["p1"], atol=1e-12)
    assert len(p1_hashes) == 1
    checkpoint = p1_hashes.pop()
    control_hash = registration["sha256"]["runs/a2_geoid_control_v1/checkpoint.pt"]
    assert checkpoint != control_hash
    for name in ("control", "transfer"):
        result = comparison["test"][name]
        assert result["split_sha256"] == split_hash and result["units"] == 164
        eq(result["fp_m2"] - result["fn_m2"], result["net_error_m2"])
    eq(comparison["test"]["control"]["threshold"], frozen["thresholds"]["p1"], atol=1e-12)

    a3 = read("runs/a3_hengzhou_water_balance_v1/report.json")
    overlap = read("runs/a3_hengzhou_water_balance_v1/p1_crosscheck.json")
    p1 = overlap["p1_quantiles_0.30"]
    p1_path = "runs/a3_hengzhou_water_balance_v1/p1_crosscheck_masks.tif"
    radar_path = "runs/a3_hengzhou_water_balance_v1/water_balance_masks.tif"
    sources.update((p1_path, radar_path))
    with rasterio.open(root / p1_path) as ds:
        assert ds.crs.to_epsg() == 32649
        support, g, a, both = ds.read() == 1
        cell = abs(ds.transform.a * ds.transform.e) / 1e6
        assert np.array_equal(both, g & a) and np.all(~both | support)
        eq(support.sum() * cell, p1["common_km2"])
        eq(both.sum() * cell, p1["both_p1_excluding_july4_water_km2"])
    p1ex = read("runs/a4_p1_excluding_prewater_exposure_v1/summary.json")
    eq(p1ex["flood_area_km2"], p1["both_p1_excluding_july4_water_km2"])

    grid = rows("runs/a4_a5_hengzhou_scenarios_v1/a4_grids_1000m.csv")
    stability = read("runs/a4_a5_hengzhou_scenarios_v1/a4_stability.json")
    dispatch_summary = rows("runs/a5_preposition_sensitivity_v1/scenario_comparison.csv")
    dispatch_grids = rows("runs/a5_preposition_sensitivity_v1/dispatch_by_grid.csv")
    main = read("runs/a5_preposition_sensitivity_v1/summary.json")["main_at_origins"]
    assert sum(main["stock"]) == 500
    per_run = defaultdict(dict)
    for row in dispatch_grids:
        key = (row["scenario"], int(row["prepositioned"]), int(row["assumed_trapped_pct"]))
        assert row["unit_id"] not in per_run[key]
        per_run[key][row["unit_id"]] = row

    chain = {}
    with rasterio.open(root / radar_path) as ds:
        assert ds.crs.to_epsg() == 32649
        pixel_km2 = abs(ds.transform.a * ds.transform.e) / 1e6
        for case in CASES:
            prefix = f"{case}_consensus_"
            valid, w0, w1, new, receded = [
                ds.read(ds.descriptions.index(prefix + k) + 1) == 1
                for k in ("valid", "w0", "w1", "new", "receded")
            ]
            assert np.array_equal(new, valid & w1 & ~w0)
            assert np.array_equal(receded, valid & w0 & ~w1)
            sat = a3["scenarios"][case]["metrics"]["consensus"]
            for mask, name in ((valid, "valid_km2"), (valid & w0, "initial_water_km2"),
                               (valid & w1, "event_water_km2"), (new, "new_km2"), (receded, "receded_km2")):
                eq(mask.sum() * pixel_km2, sat[name])
            eq(sat["new_km2"] - sat["receded_km2"], sat["net_km2"])
            eq(sat["new_km2"] / sat["valid_km2"], sat["fraction_new"])
            side = read(f"runs/a4_s1d_{case}_consensus_exposure_v1/summary.json")
            assert side["valid_band"] == prefix + "valid" and side["flood_band"] == prefix + "new"
            assert side["scenario"] == radar_path
            eq(side["flood_area_km2"], sat["new_km2"])
            selected = [r for r in grid if r["scenario"] == case]
            assert len(selected) == 117 and sum(r["eligible"] == "True" for r in selected) == 64
            eq(sum(float(r["flood_area_m2"]) for r in selected) / 1e6, sat["new_km2"])
            pop = {r["unit_id"]: float(r["exposed_population_on_supported_cells_est"] or 0)
                   for r in selected}
            road = sum(float(r["potentially_exposed_road_m"]) for r in selected)
            eq(road, side["roads_potentially_exposed_m"])
            demand = {i: n for i, n in pop.items() if n > 0}
            top = {r["unit_id"] for r in selected if r["priority_rank"] and int(r["priority_rank"]) <= 10}
            eq(sum(demand.values()), side["scale_checks"]["1000"]["people_est_on_supported_flood"])
            eq(sum(demand.values()), main["scenarios"][case]["demand"])
            eq(sum(demand.get(i, 0) for i in top), main["scenarios"][case]["top10_supported_demand"])
            for summary in (r for r in dispatch_summary if r["scenario"] == case):
                run = per_run[(case, int(summary["prepositioned"]), int(summary["assumed_trapped_pct"]))]
                assert set(run) == set(demand)
                for uid, row in run.items():
                    eq(float(row["supported_demand"]), demand[uid])
                    assert (row["a4_top10"] == "True") == (uid in top)
                eq(sum(float(row["delivered"]) for row in run.values()), float(summary["delivered"]))
                eq(sum(float(row["delivered"]) for uid, row in run.items() if uid in top),
                   float(summary["top10_delivered"]))
                assert sum(int(summary[x]) for x in ("west_stock", "southeast_stock", "temporary_2_stock", "trapped")) == 500
            chain[case] = dict(**sat, road_exposure_km=road/1000, **{
                k: main["scenarios"][case][k] for k in ("demand", "delivered", "gap", "coverage", "top10_coverage")
            }, valid_band=side["valid_band"], flood_band=side["flood_band"])
    assert len(dispatch_summary) == len(per_run) == 93
    return dict(a1=a1["metrics"]["test"], a2_holdout=comparison["test"],
                a2_original_p1=original, p1_checkpoint_sha256=checkpoint,
                geoid_control_checkpoint_sha256=control_hash, shared_p1_cutoff=frozen["thresholds"]["p1"],
                p1_crosscheck=p1, p1_exposure=p1ex, scenario_chain=chain,
                a4_stability=stability["scales"], dispatch_grid_rows=len(dispatch_grids),
                dispatch_cases=len(dispatch_summary),
                sha256={Path(path).as_posix(): digest(path) for path in sorted(sources, key=str)})


def tables(root, report):
    end = " \\\\\n"
    a = report["a2_holdout"]
    rows = []
    for label, row in (("P1 checkpoint used in Hengzhou", report["a2_original_p1"]),
                       ("Matched control, attachment only", a["control"]),
                       ("Matched experiment, GEOID + attachment", a["transfer"])):
        rows.append(f"{label} & {float(row['mean_absolute_area_error_m2'])/1e6:.4f} & "
                    f"{float(row['iou']):.3f} & {float(row['fp_m2'])/1e6:.3f} & {float(row['fn_m2'])/1e6:.3f}")
    (root/"paper"/"p1_rows.tex").write_text(end.join(rows)+end, encoding="utf-8")
    rows = []
    for case, item in report["scenario_chain"].items():
        rows.append(f"{case.title()} & {item['new_km2']:.4f} & {item['demand']:.2f} & "
                    f"{item['road_exposure_km']:.3f} & {item['delivered']:.2f} & {item['gap']:.2f} & "
                    + f"{100*item['top10_coverage']:.2f}"+r"\%")
    (root/"paper"/"scenario_chain_rows.tex").write_text(end.join(rows)+end, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--write-tex", action="store_true")
    args = parser.parse_args()
    result = audit(args.root)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.write_tex:
        tables(args.root, result)
    print(f"Verified model identity, three raster-to-dispatch branches, "
          f"{result['dispatch_cases']} stock cases and {result['dispatch_grid_rows']} grid dispatch records.")
