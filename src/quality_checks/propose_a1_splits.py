"""Generate review-only A1 splits from projected official footprints and audit leakage."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import transform_geom
from scipy.fft import dctn
from shapely import from_wkt
from shapely.geometry import mapping, shape
from shapely.strtree import STRtree

from check_split import read_keyed_csv, verify


def components(geometries, distance):
    root = list(range(len(geometries)))

    def find(node):
        while root[node] != node:
            root[node] = root[root[node]]
            node = root[node]
        return node

    for i, j in STRtree(geometries).query(geometries, predicate="dwithin", distance=distance).T:
        if i < j:
            root[find(i)] = find(j)
    by_root = defaultdict(list)
    for i in range(len(geometries)):
        by_root[find(i)].append(i)
    return sorted(by_root.values(), key=lambda group: (-len(group), group[0]))


def zone_for(geometry, splits, boundaries, half_buffer):
    left, _, right, _ = geometry.bounds
    for i, split in enumerate(splits):
        if i > 0 and left < boundaries[i - 1] + half_buffer:
            continue
        if i < len(boundaries) and right > boundaries[i] - half_buffer:
            continue
        return split
    return "excluded"


def fingerprints(rows, role):
    samples = []
    hashes = []
    for row in rows:
        with rasterio.open(row[f"{role}_path"]) as src:
            indexes = [1, 2, 3] if role == "optical" else [1]
            reduced = src.read(indexes, out_shape=(len(indexes), 32, 32),
                               resampling=Resampling.average, masked=True)
        layer = reduced.astype("float32").mean(axis=0).filled(0)
        low = dctn(layer, norm="ortho")[:8, :8].ravel()[1:]
        hashes.append(low > np.median(low))
        samples.append(layer)
    return np.array(hashes), np.array(samples)


def near_duplicates(ids, split, features):
    close_hash = Counter()
    confirmed = []
    for role, (bits, samples) in features.items():
        for i, sid in enumerate(ids):
            if split[i] == "excluded" or samples[i].std() < 3:
                continue
            distances = np.count_nonzero(bits[i + 1:] != bits[i], axis=1)
            for j in np.flatnonzero(distances <= 5) + i + 1:
                if split[j] in ("excluded", split[i]) or samples[j].std() < 3:
                    continue
                close_hash[role] += 1
                a, b = samples[i].ravel(), samples[j].ravel()
                corr = float(np.corrcoef(a, b)[0, 1])
                mae = float(np.mean(np.abs(a - b)))
                if corr >= 0.98 and mae <= 8:
                    confirmed.append({"role": role, "sample_pair": [sid, ids[j]],
                                      "correlation": corr, "downsampled_mae_dn": mae,
                                      "phash_hamming": int(distances[j - i - 1])})
    return {"method": "Per modality: same orientation, 32x32 average; 63-bit DCT pHash Hamming <=5; "
                      "then correlation >=0.98 and average difference <=8 uint8 DN; SD >=3 on both tiles.",
            "hash_candidates": dict(close_hash), "screen_hits": confirmed}


def min_cross_distances(geometries, splits):
    groups = {s: [g for g, assigned in zip(geometries, splits) if assigned == s]
              for s in ("train", "val", "test")}
    results = {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        _, distances = STRtree(groups[b]).query_nearest(groups[a], return_distance=True)
        results[f"{a}:{b}"] = float(distances.min())
    return results


def propose(manifest, raster_metadata, settings, output):
    ids_to_row = read_keyed_csv(manifest)
    ids = sorted(ids_to_row, key=int)
    rows = [ids_to_row[i] for i in ids]
    geoms = [shape(transform_geom(row["crs"], "EPSG:32650",
                                  mapping(from_wkt(row["union_footprint_wkt"])))) for row in rows]
    clusters = components(geoms, settings["coarse_component_distance_m"])
    west, east = sorted(clusters[:2], key=lambda c: np.mean([geoms[i].centroid.x for i in c]))
    center_x = np.array([g.centroid.x for g in geoms])
    metadata = [json.loads(line) for line in raster_metadata.read_text(encoding="utf-8").splitlines()]
    quarantine = {str(i): "inspected_registration" for i in settings["registration_ids"]}
    for row in metadata:
        error = abs(row["label"]["transform"][0] / row["optical"]["transform"][0] - 1)
        if error > settings["label_grid_spacing_outlier_relative"]:
            quarantine[str(row["sample_id"])] = "label_grid_width_outlier"
    for sid in settings["nontrivial_identical_label_exclude_ids"]:
        quarantine[str(sid)] = "nontrivial_identical_label_pair"
    label_reviewed = {str(sid) for sid in settings["label_review_ids"]}
    features = {role: fingerprints(rows, role) for role in ("optical", "sar")}
    output.mkdir(parents=True, exist_ok=True)
    cluster_index = {j: i for i, group in enumerate(clusters) for j in group}
    proposals = {
        "candidate_A_within_regions": {
            "west": { "boundaries": np.quantile(center_x[west], [0.62, 0.80]).tolist(),
                      "splits": ["train", "val", "test"]},
            "east": { "boundaries": np.quantile(center_x[east], [0.62, 0.80]).tolist(),
                      "splits": ["train", "val", "test"]},
        },
        "candidate_B_east_holdout": {
            "west": { "boundaries": [float(np.quantile(center_x[west], 0.74))],
                      "splits": ["train", "val"]},
            "east": { "boundaries": [], "splits": ["test"]},
        },
    }
    half_buffer = settings["buffer_m"] / 2
    for name, plan in proposals.items():
        choices = ["train"] * len(rows)
        if name == "candidate_B_east_holdout":
            middle = (center_x[west].mean() + center_x[east].mean()) / 2
            for component in clusters[2:]:
                if center_x[component].mean() > middle:
                    for i in component:
                        choices[i] = "test"
        for region, group in (("west", west), ("east", east)):
            for i in group:
                choices[i] = zone_for(geoms[i], plan[region]["splits"], plan[region]["boundaries"], half_buffer)
        exclusions = {}
        for i, sid in enumerate(ids):
            if sid in quarantine:
                choices[i] = "excluded"
                exclusions[sid] = quarantine[sid]
            elif sid in label_reviewed and choices[i] != "train":
                choices[i] = "excluded"
                exclusions[sid] = "label_reviewed"
            elif choices[i] == "excluded":
                exclusions[sid] = "within_boundary_buffer_or_crosses_it"
        csv_path = output / f"{name}.csv"
        with csv_path.open("x", newline="", encoding="utf-8") as stream:
            w = csv.writer(stream)
            w.writerow(["sample_id", "group_id", "split", "split_version"])
            for i, sid in enumerate(ids):
                w.writerow([sid, f"geo{cluster_index[i] + 1}_{choices[i]}", choices[i], name + "_v1_unlocked"])
        report = verify(manifest, csv_path, settings["buffer_m"])
        report.update({"status": "CANDIDATE_NOT_LOCKED", "geometry_component_sizes": list(map(len, clusters)),
                       "plan_geometry_only": plan, "split_counts": Counter(choices),
                       "min_cross_set_footprint_distance_m": min_cross_distances(geoms, choices),
                       "excluded_by_sample_id": exclusions,
                       "near_duplicate_screen": near_duplicates(ids, choices, features),
                       "input_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()})
        with (output / f"{name}_qc.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2)
        print(name, dict(report["split_counts"]), "violations", len(report["violations"]),
              "near-duplicate hits", len(report["near_duplicate_screen"]["screen_hits"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("raster_metadata", type=Path)
    p.add_argument("settings", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    propose(a.manifest, a.raster_metadata, json.loads(a.settings.read_bytes()), a.output)
