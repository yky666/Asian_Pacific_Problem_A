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
    ))
    paths.update(Path(f"runs/a4_s1d_{case}_consensus_exposure_v1/road_intersections.geojson")
                 for case in ("strict", "central", "broad"))
    paths.update(Path("runs/a1_candidate_A_cnn_band4_v1")/name for name in (
        "frozen_threshold.json", "optical_band4_audit.json", "run.json", "split_qc.json",
        "summary.json", "test_per_tile_metrics.csv", "training.json", "training_history.json",
        "val_per_tile_metrics.csv",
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
