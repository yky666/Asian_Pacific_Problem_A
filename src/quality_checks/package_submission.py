"""Build an archive from the audited run products and manuscript inputs."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile


def build(root, output, disclosure):
    report = json.loads((root/"paper/numeric_audit.json").read_text(encoding="utf-8"))
    paths = {Path(p) for p in report["sha256"]}
    for folder in ("src", "configs"):
        paths.update(p.relative_to(root) for p in (root/folder).rglob("*")
                     if p.suffix in {".py", ".sh", ".json", ".csv", ".xml", ".yaml", ".yml"})
    paths.update(Path("paper")/name for name in (
        "main.tex", "q1_verified.tex", "ai_usage.tex", "recommendation_letter.tex",
        "apmcmthesis.cls", "apmcmthesis.cfg",
        "p1_rows.tex", "scenario_chain_rows.tex", "numeric_audit.json", "REPRODUCE.md", "SUBMISSION_CHECK.md",
        "scope_dispatch_rows.tex", "scope_dispatch_text.tex",
        "expanded_plan_rows.tex",
    ))
    for texfile in ("main.tex", "q1_verified.tex"):
        path = root/"paper"/texfile
        for figure in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^{}]+)\}", path.read_text(encoding="utf-8")):
            paths.add((path.parent/figure).resolve().relative_to(root))
    paths.update(Path(p) for p in (
        "runs/a4_a5_hengzhou_scenarios_v1/osm_buffered_graph.json",
        "runs/a5_reachability_alternatives_v3/comparisons.csv",
        "runs/a5_reachability_alternatives_v3/summary.json",
        "runs/a5_reachability_alternatives_v3/causes_per_grid.csv",
        "runs/a5_reachability_alternatives_v3/route_examples.geojson",
        "runs/a3_hengzhou_expanded_v1/expanded_masks.tif",
        "runs/a3_hengzhou_expanded_v1/a3_earlier_layers.tif",
        "runs/a3_hengzhou_expanded_v1/coverage.json",
        "runs/a2_full_validation_v1_summary/model_summary.csv",
        "runs/a2_grouped_comparison_v1/group_tradeoff.csv",
        "runs/a2_grouped_comparison_v1/scope.json",
        "runs/a2_rf_threshold_diagnostic_v1/per_tile.csv",
        "runs/a2_validation_intake_v1/validation_cases.csv",
        "runs/a2_geoid_control_v1/test_comparison_per_tile.csv",
        "runs/a2_geoid_transfer_v1/test_comparison_per_tile.csv",
        "runs/a2_extreme_grade_spatial_v1/summary.csv",
        "runs/a2_landcover_taxonomy_summary_v2.csv",
        "runs/a1_validation_study_v1/summary.json",
        "runs/a1_landcover_diagnostics_v1/landcover_metrics.csv",
        "data/meta/a1_preparation_v1/candidate_A_within_regions_qc.json",
        "logs/public_transfer/a2_public_geoid_v1/deduplicated_train_manifest.csv",
        "logs/public_transfer/a2_public_geoid_v1/deduplicated_test_manifest.csv",
        "docs/ai_usage/2026-11-26.md",
        "docs/ai_usage/2026-11-27.md",
        "docs/ai_usage/2026-11-28.md",
        "docs/source_notes/a3_a5_external_evidence_followup_2026-11-28.md",
        "docs/source_notes/q4_team_revision_2026-11-29.md",
    ))
    paths.update(Path(f"runs/a4_s1d_{case}_consensus_exposure_v1/road_intersections.geojson")
                 for case in ("strict", "central", "broad"))
    paths.update(Path("runs/a1_candidate_A_cnn_band4_v1")/name for name in (
        "frozen_threshold.json", "optical_band4_audit.json", "run.json", "split_qc.json",
        "summary.json", "test_per_tile_metrics.csv", "training.json", "training_history.json",
        "val_per_tile_metrics.csv",
    ))
    paths.update(Path(p) for p in (
        "runs/a1_band4_comparison_v1/summary.json",
        "runs/a1_candidate_A_cnn_rgb_sar_v1/frozen_threshold.json",
        "runs/a1_candidate_A_cnn_rgb_sar_v1/run.json",
        "runs/a1_candidate_A_cnn_rgb_sar_v1/summary.json",
        "runs/a1_candidate_A_cnn_rgb_sar_v1/training.json",
        "runs/a1_candidate_A_rf_band4_v1/run.json",
        "runs/a1_candidate_A_rf_band4_v1/summary.json",
        "runs/a3_a4_hengzhou_evidence_v1/priority_comparison.csv",
        "runs/a3_a4_hengzhou_evidence_v1/summary.json",
    ))
    paths.update(Path("runs/a2_team_per_class_rf_reference_v1")/name for name in (
        "LICENSE", "metrics.json", "tiles.csv", "model_params.json", "split.csv", "provenance.json",
    ))
    paths.update(Path("runs/a4_hengzhou_expanded_inputs_v1")/name for name in (
        "aoi_candidate.geojson", "roads_source.geojson", "facility_candidates.geojson",
        "risk_units_1000m.geojson", "risk_units_2000m.geojson", "source_qc.json",
    ))
    wider = Path("runs/a4_a5_hengzhou_expanded_v1")
    paths.update(wider/name for name in (
        "a4_grids_1000m.csv", "a4_grids_2000m.csv", "a4_stability.json", "scope_comparison.csv",
        "scope_comparison.json", "expanded_dispatch_by_grid.csv", "od_costs_minutes.csv",
    ))
    for case in ("strict", "central", "broad"):
        location = wider/f"a4_s1d_{case}_consensus_exposure_v1"
        paths.update(location/name for name in (
            "summary.json", "exposure_1000m.csv", "exposure_2000m.csv", "road_intersections.geojson",
        ))
    paths.update(Path("runs/a5_expanded_plans_v1")/name for name in (
        "report.json", "west_frontier.geojson", "west_grid_diagnostics.csv",
        "dispatch_by_grid.csv", "od_costs.csv",
    ))
    paths.add(Path("docs/source_notes/a5_expanded_plans_2026-11-28.md"))
    paths.update(Path("runs/a5_expanded_preposition_sweep_v1")/name for name in (
        "summary.json", "scenario_results.csv", "worst_cases.csv", "dispatch_by_grid.csv",
    ))
    paths.add(Path("docs/source_notes/a5_expanded_preposition_sweep_2026-11-28.md"))
    paths.update(Path("runs/a5_expanded_access_stress_v1")/name for name in (
        "summary.json", "scenario_results.csv", "worst_cases.csv", "dispatch_by_grid.csv",
    ))
    paths.add(Path("docs/source_notes/a5_expanded_access_stress_2026-11-28.md"))
    paths.update(Path("runs/a5_expanded_backup_hubs_v1")/name for name in (
        "report.json", "candidate_nodes.csv", "sites.csv", "scenario_results.csv", "worst_cases.csv",
        "dispatch_by_grid.csv", "route_audit.csv", "routes.geojson",
    ))
    paths.add(Path("docs/source_notes/a5_expanded_backup_hubs_2026-11-29.md"))
    paths.add(Path("docs/ai_usage/2026-11-29.md"))
    paths.add(Path("paper/figures/a5_backup_hybrid_routes.png"))
    paths.update(Path("runs/a5_expanded_single_backup_v1")/name for name in (
        "report.json", "scenario_results.csv", "worst_cases.csv", "dispatch_by_grid.csv", "feeder_routes.csv",
        "feeder_routes.geojson", "split_comparison.csv", "storage_inventory.json",
    ))
    paths.add(Path("docs/source_notes/a5_single_backup_2026-11-29.md"))
    paths.update(Path("runs/a5_expanded_third_backup_v3")/name for name in (
        "summary.json", "central_B_diagnostics.csv", "repair_only_segments.csv", "counterfactual_route_tests.csv",
        "screen_trials.csv", "scenario_results.csv", "dispatch_by_grid.csv", "routes.geojson",
    ))
    paths.update(Path("runs/a4_core_indicator_audit_v1")/name for name in ("summary.json", "grid_sensitivity.csv"))
    paths.add(Path("docs/source_notes/a5_third_backup_2026-11-29.md"))
    paths.add(Path("docs/team_decisions/problem_a_requirement_audit_2026-11-29.md"))
    paths.update(Path("runs/a5_expanded_x474_c_sweep_v2")/name for name in (
        "summary.json", "scenario_results.csv", "worst_cases.csv", "dispatch_by_grid.csv",
        "C_ingress_checks.csv", "X474_segment_samples.csv", "C_site.csv", "C_storage_inventory.json", "anchors.geojson",
    ))
    paths.add(Path("docs/source_notes/a3_a5_x474_c_followup_2026-11-29.md"))
    paths.update(Path("runs/a5_expanded_partial_c_v1")/name for name in (
        "summary.json", "scenario_results.csv", "thresholds.csv", "robust_thresholds.csv", "custody_examples.csv",
    ))
    paths.add(Path("docs/source_notes/a5_partial_c_2026-11-29.md"))
    paths.update(Path("runs/a5_adaptive_c_v1")/name for name in (
        "summary.json", "scenario_results.csv", "worst_cases.csv",
    ))
    paths.add(Path("docs/source_notes/a5_adaptive_c_2026-11-29.md"))
    paths.update(Path("runs/a5_road_restoration_v1")/name for name in (
        "summary.json", "scenario_results.csv", "worst_cases.csv", "dispatch_by_grid.csv", "segments.csv", "segments.geojson",
    ))
    paths.add(Path("docs/source_notes/a5_road_restoration_2026-11-29.md"))
    paths.update(Path("runs/a5_restoration_stock_v1")/name for name in (
        "summary.json","scenario_results.csv","worst_cases.csv","dispatch_by_grid.csv",
    ))
    paths.update(Path("runs/a4_osm_relief_candidates_v3")/name for name in (
        "summary.json","candidates.csv","candidates.geojson",
    ))
    paths.add(Path("docs/source_notes/a5_restoration_stock_2026-11-29.md"))
    paths.update(Path("runs/a5_extra_segments_v1")/name for name in (
        "summary.json","scenario_results.csv","worst_cases.csv","five_seven.csv","new_grids.csv",
    ))
    paths.update(Path(p) for p in (
        "docs/source_notes/a5_extra_segments_2026-11-29.md",
        "runs/a1_a2_holdout_support_v1/summary.json",
        "runs/a3_a4_hengzhou_evidence_v1/independent_20260707.json",
    ))
    paths.update(Path("runs/a5_grid6_floor_v1")/name for name in (
        "summary.json","outcomes.csv","reduced_grids.csv","connector_audit.csv",
    ))
    paths.add(Path("docs/source_notes/a5_grid6_floor_2026-11-29.md"))
    paths.update(Path("runs/a5_grid6_handoff_v2")/name for name in (
        "summary.json","outcomes.csv","handoffs.csv","reduced_grids.csv","routes.geojson",
    ))
    paths.add(Path("docs/source_notes/a5_grid6_handoff_2026-11-29.md"))
    paths.update(Path("runs/a5_grid6_boat_v2")/name for name in (
        "summary.json","outcomes.csv","handoffs.csv","reduced_grids.csv","routes.geojson",
    ))
    paths.add(Path("docs/source_notes/a5_grid6_boat_2026-11-29.md"))
    paths.update(Path("runs/a5_grid6_uav_v1")/name for name in (
        "summary.json","outcomes.csv","sites.csv","reduced_grids.csv","routes.geojson","G209_edges.csv",
    ))
    paths.update(Path("runs/a5_uav_inputs_v1")/name for name in ("worldcover_10m.tif","worldcover_source.json"))
    paths.add(Path("docs/source_notes/a5_grid6_uav_2026-11-29.md"))
    paths.update(p.relative_to(root) for p in (root/"runs/q4_team_13_v1").iterdir() if p.is_file())
    # Detailed figures retained with their result tables after print consolidation.
    paths.update(Path(name) for name in (
        'paper/figures/a3_scope_change.png',
        'paper/figures/a3_expanded_coverage.png',
        'paper/figures/a4_priority_road_details.png',
        'paper/figures/q4_severity_atlas.png',
        'paper/figures/a5_adaptive_c.png',
        'paper/figures/a5_backup_feeder_routes.png',
        'paper/figures/a5_backup_hub_routes.png',
        'paper/figures/a5_dry_handoff.png',
        'paper/figures/a5_expanded_access_stress.png',
        'paper/figures/a5_extra_segments.png',
        'paper/figures/a5_grid6_boat.png',
        'paper/figures/a5_grid6_floor.png',
        'paper/figures/a5_partial_c.png',
        'paper/figures/a5_road_restoration.png',
        'paper/figures/a5_route_examples.png',
        'paper/figures/a5_single_backup_stress.png',
        'paper/figures/a5_x474_c_sweep.png',
    ))
    paths.add(Path("paper/figures/a5_expanded_preposition_sweep.png"))
    paths.update(Path("runs/a3_terrain_display_v1")/name for name in (
        "terrain_90m.tif", "rivers.json", "sources.json",
    ))
    entries = {p.as_posix(): root/p for p in paths}
    entries["AI工具使用详情.pdf"] = disclosure
    entries["README.md"] = root/"paper"/"REPRODUCE.md"
    with ZipFile(output, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        manifest = []
        for name, path in sorted(entries.items()):
            data = path.read_bytes()
            manifest.append(f"{hashlib.sha256(data).hexdigest()}  {name}")
            archive.writestr(name, data)
        archive.writestr("SHA256SUMS.txt", "\n".join(manifest)+"\n")
    with ZipFile(output) as archive:
        if archive.testzip():
            raise ValueError("Archive CRC check failed")
    print(f"Packaged {len(entries)} files plus checksums.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("disclosure", type=Path)
    args = parser.parse_args()
    build(args.root.resolve(), args.output, args.disclosure)
