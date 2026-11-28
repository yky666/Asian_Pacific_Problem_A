"""Cross-check archived A3 masks against the Zenodo-derived radar evidence and rank A4 grids."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject

from compute_a4_exposure import run as exposure
from score_a4_scenario_stability import rank_scenario

ZENODO = "https://zenodo.org/records/21403922"
STRATA = ("neither", "p1_only", "central_only", "both")


def read_named(dataset, name):
    return dataset.read(dataset.descriptions.index(name) + 1) == 1


def external_mask(external, date, grid):
    with (external / "MANIFEST_SHA256.csv").open(encoding="utf-8-sig", newline="") as stream:
        manifest = {Path(row["repository_path"]).name: row["sha256"] for row in csv.DictReader(stream)}
    paths = [external / f"{stem}_{date}.tif" for stem in
             ("regional_flood_evidence", "valid_observation_support")]
    checksums = {}
    for path in paths:
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if manifest[path.name] != actual:
            raise ValueError(f"Source checksum mismatch: {path}")
        checksums[path.name] = actual
    with rasterio.open(paths[0]) as evidence, rasterio.open(paths[1]) as support:
        if (evidence.crs, evidence.transform, evidence.shape) != (support.crs, support.transform, support.shape):
            raise ValueError("External flood and support rasters are on different grids")
        values, observed = evidence.read(1), support.read(1) == 1
        if evidence.res != (30, 30) or not np.array_equal(values != 255, observed):
            raise ValueError("Unexpected external support or resolution")
        result = np.full(grid.shape, 255, dtype=np.uint8)
        reproject(values, result, src_transform=evidence.transform, src_crs=evidence.crs,
                  dst_transform=grid.transform, dst_crs=grid.crs, src_nodata=255,
                  dst_nodata=255, resampling=Resampling.nearest)
    return result, checksums


def compare(raster_dir, external, a4_inputs, population, out):
    out.mkdir(parents=True, exist_ok=False)
    with rasterio.open(raster_dir / "p1_crosscheck_masks.tif") as p1, \
         rasterio.open(raster_dir / "water_balance_masks.tif") as radar:
        if (p1.crs, p1.transform, p1.shape) != (radar.crs, radar.transform, radar.shape):
            raise ValueError("P1 and radar must share the reference grid")
        area_km2 = abs(p1.transform.a * p1.transform.e) / 1e6
        common = read_named(p1, "valid") & read_named(radar, "central_consensus_valid")
        proposed = read_named(p1, "both_p1_excluding_july4_water") & common
        consensus = read_named(radar, "central_consensus_new") & common
        pre = read_named(radar, "central_consensus_w0")
        profile = p1.profile
        external_results = {}
        for date in ("2026-07-06", "2026-07-07"):
            observed, hashes = external_mask(external, date, p1)
            valid = common & (observed != 255)
            flood = valid & (observed == 1) & ~pre
            strata = (valid & ~proposed & ~consensus, valid & proposed & ~consensus,
                      valid & ~proposed & consensus, valid & proposed & consensus)
            external_results[date] = {
                "support_km2": int(valid.sum()) * area_km2,
                "new_evidence_km2": int(flood.sum()) * area_km2,
                "checked_sha256": hashes,
                "strata": {key: {"area_km2": int(c.sum()) * area_km2,
                                 "external_detection_km2": int((c & flood).sum()) * area_km2,
                                 "external_detection_fraction": float(flood[c].mean()) if c.any() else None}
                           for key, c in zip(STRATA, strata, strict=True)},
            }
    scenario_names = ("p1_agreement", "central_radar")
    with rasterio.open(out / "matched_a4_masks.tif", "w", **{**profile, "count": 3}) as ds:
        ds.write(np.stack((common, proposed, consensus)).astype(np.uint8))
        ds.descriptions = ("valid", *scenario_names)
    metrics = {}
    rankings = {}
    for scenario in scenario_names:
        target = out / scenario
        exposure(out / "matched_a4_masks.tif", ("valid", scenario), a4_inputs, population, target)
        results = json.loads((target / "summary.json").read_bytes())
        metrics[scenario] = {"new_area_km2": results["flood_area_km2"], **results["scale_checks"]["1000"]}
        with (target / "exposure_1000m.csv").open(newline="", encoding="utf-8") as stream:
            rows = {row["unit_id"]: {k: float(v) if v else None for k, v in row.items() if k != "unit_id"}
                    for row in csv.DictReader(stream)}
        order = rank_scenario(rows)
        rankings[scenario] = rows, order

    p1_rows, p1_order = rankings["p1_agreement"]
    radar_rows, radar_order = rankings["central_radar"]
    if set(p1_order) != set(radar_order):
        raise ValueError("A4 ranks use different eligible pixels")
    report = {
        "external_source": ZENODO,
        "external_sampling": "30 m product raster transferred by nearest neighbor; intersect common validity; exclude local 4 July water",
        "external_observations": {
            "2026-07-06": "LT-1B HH, about one day earlier; independent acquisition and different observation time",
            "2026-07-07": "GF-3B HH/HV, same GF-3B acquisition used in A3; independent processing",
        },
        "external_crosscheck": external_results,
        "a4_matched_support_km2": int(common.sum()) * area_km2,
        "a4_eligible_grids": len(radar_order),
        "a4_changed_grades": sum(p1_rows[g]["grade"] != radar_rows[g]["grade"] for g in radar_order),
        "a4_p1_positive_priority_grids": sum(p1_rows[g]["priority_score"] > 0 for g in p1_order),
        "a4_top10_shared": sorted(set(p1_order[:10]) & set(radar_order[:10])),
        "a4_top10": {key: order[:10] for key, (_, order) in rankings.items()},
        "a4_scenarios": metrics,
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (out / "priority_comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("unit_id", "p1_rank", "p1_score", "p1_grade", "central_rank", "central_score", "central_grade"))
        for g in radar_order:
            writer.writerow([g]+[rows[g][k] for rows in (p1_rows, radar_rows)
                                 for k in ("priority_rank", "priority_score", "grade")])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raster_dir", "external", "a4_inputs", "population", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    compare(**vars(args))

