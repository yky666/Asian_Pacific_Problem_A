"""Read-only audit of the official TAR and its existing extracted GeoTIFFs."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import tarfile

import numpy as np
import rasterio
from shapely import box, union_all
from shapely.strtree import STRtree


ROLES = {
    "optical": ("pre-disaster optical images", "before_s2"),
    "sar": ("post-disaster SAR images", "after_gf3_hh"),
    "label": ("label information", "label"),
}


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def inspect(path):
    with rasterio.open(path) as ds:
        pixels = ds.read()
        valid = ds.dataset_mask() != 0
        metadata = {
            "crs": str(ds.crs), "bounds": tuple(ds.bounds),
            "transform": tuple(ds.transform)[:6], "shape": pixels.shape,
            "dtypes": ds.dtypes, "driver": ds.driver,
            "bands": [band.name for band in ds.colorinterp],
            "descriptions": ds.descriptions, "nodata": ds.nodatavals,
            "mask_flags": [[flag.name for flag in band] for band in ds.mask_flag_enums],
            "tags": ds.tags(), "band_tags": [ds.tags(i) for i in ds.indexes],
            "valid_pixels": int(valid.sum()),
            "minmax": [(int(band.min()), int(band.max())) for band in pixels],
            "pixel_sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
        }
    return metadata, pixels, valid


def audit(archive, extracted, output):
    grouped = defaultdict(dict)
    tracked = set()
    signatures = {role: Counter() for role in ROLES}
    digests = {role: defaultdict(list) for role in ROLES}
    with tarfile.open(archive, "r|") as tar:
        for member in tar:
            if member.isdir():
                continue
            parts = Path(member.name).parts
            if not member.isfile() or len(parts) != 3 or parts[0] != extracted.name:
                raise ValueError(f"Unexpected TAR member: {member.name}")
            role, prefix = next((r, p) for r, (d, p) in ROLES.items() if d == parts[1])
            match = re.fullmatch(prefix + r"_(\d+)\.tif", parts[2], re.IGNORECASE)
            if not match:
                raise ValueError(f"Unexpected filename: {member.name}")
            sid = int(match[1])
            path = extracted.joinpath(*parts[1:])
            content_sha = hashlib.file_digest(tar.extractfile(member), "sha256").hexdigest()
            if role in grouped[sid] or hashlib.sha256(path.read_bytes()).hexdigest() != content_sha:
                raise ValueError(f"Duplicate TAR member or byte mismatch: {path}")
            tracked.add(path)
            metadata, pixels, valid = inspect(path)
            signature = {k: v for k, v in metadata.items() if k not in {
                "transform", "bounds", "valid_pixels", "minmax", "pixel_sha256",
            }}
            signatures[role][json.dumps(signature, sort_keys=True)] += 1
            digests[role][metadata["pixel_sha256"]].append(sid)
            metadata.update(path=str(path), sha256=content_sha)
            if role == "label":
                values, counts = np.unique(pixels[0][valid], return_counts=True)
                metadata["value_counts"] = dict(zip(map(int, values), map(int, counts)))
            if role == "optical" and metadata["bands"][-1] == "alpha":
                metadata["alpha_values"] = [int(v) for v in np.unique(pixels[-1])]
            grouped[sid][role] = metadata

    actual = {path for path in extracted.rglob("*") if path.is_file()}
    if actual != tracked or set(grouped) != set(range(1001, 2001)):
        raise ValueError("Extracted files or sample IDs differ from expected inventory")

    manifest = []
    footprints = []
    label_footprints = []
    offsets = defaultdict(list)
    far_edge_offsets = defaultdict(list)
    overlap_ratios = defaultdict(list)
    for sid, layers in sorted(grouped.items()):
        if layers.keys() != ROLES.keys():
            raise ValueError(f"Incomplete triplet: {sid}")
        label = layers["label"]
        lx, _, left, _, ly, top = label["transform"]
        label_footprints.append(box(*label["bounds"]))
        polygons = []
        flags = []
        for role, layer in layers.items():
            x, rx, lft, ry, y, tp = layer["transform"]
            if layer["crs"] != "EPSG:4326" or rx or ry or x <= 0 or y >= 0:
                raise ValueError(f"Unexpected grid for {sid} {role}")
            polygons.append(box(*layer["bounds"]))
            if role != "label":
                offset = ((lft - left) / lx, (tp - top) / abs(ly))
                offsets[role].append((sid, *offset, abs(x / lx - 1), abs(y / ly - 1)))
                far_edge_offsets[role].append((sid,
                    (layer["bounds"][2] - label["bounds"][2]) / lx,
                    (layer["bounds"][1] - label["bounds"][1]) / abs(ly)))
                if layer["transform"] != label["transform"]:
                    flags.append(f"{role}_grid_differs")
                overlap_ratios[role].append(
                    polygons[-1].intersection(box(*label["bounds"])).area
                    / box(*label["bounds"]).area
                )
        footprints.append(union_all(polygons))
        manifest.append({
            "sample_id": sid, **{f"{role}_path": layers[role]["path"] for role in ROLES},
            "group_id": "UNKNOWN", "bounds": json.dumps(label["bounds"]), "crs": label["crs"],
            "transform": json.dumps(label["transform"]),
            "bands": json.dumps({r: d["bands"] for r, d in layers.items()}),
            "nodata": json.dumps({r: d["nodata"] for r, d in layers.items()}),
            "valid_pixels": label["valid_pixels"],
            "positive_pixels": label["value_counts"].get(1, 0),
            "label_semantics": "UNKNOWN",
            "qc_flags": "|".join(flags + ["physical_coregistration_unverified"]),
            **{f"{r}_pixel_sha256": d["pixel_sha256"] for r, d in layers.items()},
            "union_footprint_wkt": footprints[-1].wkt,
        })

    ids = [row["sample_id"] for row in manifest]
    overlap_pairs = []
    for i, j in STRtree(footprints).query(footprints, predicate="intersects").T:
        if i >= j:
            continue
        area = footprints[i].intersection(footprints[j]).area
        if area > 0:
            overlap_pairs.append({
                "left_id": ids[i], "right_id": ids[j],
                "intersection_deg2": area,
                "fraction_of_smaller": area / min(footprints[i].area, footprints[j].area),
            })
    overlap_pairs.sort(key=lambda row: (row["left_id"], row["right_id"]))
    label_overlaps = sum(label_footprints[i].intersection(label_footprints[j]).area > 0
                         for i, j in STRtree(label_footprints).query(label_footprints, predicate="intersects").T
                         if i < j)
    fractions = [row["positive_pixels"] / row["valid_pixels"] for row in manifest]
    label_counts = Counter()
    for layers in grouped.values():
        label_counts.update(layers["label"]["value_counts"])
    duplicates = {
        role: [sorted(items) for items in by_hash.values() if len(items) > 1]
        for role, by_hash in digests.items()
    }
    with archive.open("rb") as stream:
        archive_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    summary = {
        "archive": str(archive), "archive_sha256": archive_hash,
        "archive_bytes": archive.stat().st_size, "triplets": len(manifest),
        "files_verified_against_tar": len(tracked), "label_counts": label_counts,
        "label_positive_fraction": label_counts[1] / sum(label_counts.values()),
        "label_fraction_p0_p10_p50_p90_p100": np.percentile(fractions, [0, 10, 50, 90, 100]).tolist(),
        "zero_label_tiles": [row["sample_id"] for row in manifest if not row["positive_pixels"]],
        "spatial_bounds_union": union_all(footprints).bounds,
        "metadata_signatures": {r: [{"count": n, **json.loads(k)} for k, n in c.items()]
                                for r, c in signatures.items()},
        "raster_width_spacing_deg": {role: sorted({layers[role]["transform"][0] for layers in grouped.values()})
                                     for role in ROLES},
        "tiles_with_masked_pixels": {role: sum(int(layers[role]["valid_pixels"] < np.prod(layers[role]["shape"][1:]))
                                             for layers in grouped.values()) for role in ROLES},
        "optical_tiles_with_intermediate_alpha": sum(any(0 < a < 255 for a in layers["optical"]["alpha_values"])
                                                     for layers in grouped.values()),
        "duplicate_pixel_groups": duplicates,
        "positive_area_overlap_pairs": len(overlap_pairs),
        "label_only_positive_area_overlap_pairs": label_overlaps,
        "tiles_with_overlap": len({row[k] for row in overlap_pairs for k in ("left_id", "right_id")}),
        "max_overlap_example": max(overlap_pairs, key=lambda r: r["fraction_of_smaller"], default=None),
        "grid_offset": {r: {
            "max_axis_shift_example_id_dx_dy_relative_res_x_y":
                max(values, key=lambda v: max(abs(v[1]), abs(v[2]))),
            "max_euclidean_origin_shift_pixels": max(np.hypot(v[1], v[2]) for v in values),
            "max_relative_pixel_size_difference": max(max(v[3:]) for v in values),
            "max_far_edge_shift_example_id_dx_dy":
                max(far_edge_offsets[r], key=lambda v: max(abs(v[1]), abs(v[2]))),
            "grids_identical_to_label": sum(
                layers[r]["transform"] == layers["label"]["transform"] for layers in grouped.values()
            ),
            "min_header_footprint_overlap_fraction": min(overlap_ratios[r]),
        } for r, values in offsets.items()},
    }
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "manifest.csv", list(manifest[0]), manifest)
    write_csv(output / "overlap_pairs.csv",
              ["left_id", "right_id", "intersection_deg2", "fraction_of_smaller"], overlap_pairs)
    (output / "attachment_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (output / "raster_metadata.jsonl").open("w", encoding="utf-8") as stream:
        for sid, layers in sorted(grouped.items()):
            stream.write(json.dumps({"sample_id": sid, **layers}, ensure_ascii=False) + "\n")
    print(f"{len(tracked)} TAR members verified; {len(overlap_pairs)} overlapping pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("extracted", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit(args.archive.resolve(), args.extracted.resolve(), args.output)
