"""Materialize a diagnostic A1 input cache shared by both unlocked candidates."""

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject


OFFICIAL_ARCHIVE_SHA256 = "e120bae499d868e486bdec8033db8f21ab80407d7a00d1913fafb043b5ccbff0"
BANDS = ("pre_red_dn", "pre_green_dn", "pre_blue_dn", "post_sar_dn")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def keyed_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = {row["sample_id"]: row for row in rows}
    if len(rows) != len(result):
        raise ValueError(f"Duplicate sample ID in {path}")
    return result


def checked_path(manifest, metadata, role):
    path = Path(manifest[f"{role}_path"]).resolve()
    if path != Path(metadata[role]["path"]).resolve() or digest(path) != metadata[role]["sha256"]:
        raise ValueError(f"Source differs from the official audit: {path}")
    return path


def on_label_grid(data, label, indexes):
    src_valid = data.dataset_mask() != 0
    projected_valid = np.zeros(label.shape, dtype=np.uint8)
    geometry = dict(src_transform=data.transform, src_crs=data.crs,
                    dst_transform=label.transform, dst_crs=label.crs)
    reproject(src_valid.astype("uint8"), projected_valid, **geometry, resampling=Resampling.nearest)
    pixels = data.read(indexes).astype("float32")
    pixels[:, ~src_valid] = np.nan
    output = np.full((len(indexes), *label.shape), np.nan, dtype="float32")
    reproject(pixels, output, **geometry, src_nodata=np.nan, dst_nodata=np.nan,
              resampling=Resampling.bilinear)
    return output, (projected_valid != 0) & np.isfinite(output).all(axis=0)


def write_and_check(path, profile, values, descriptions, tags):
    count = values.shape[0]
    with rasterio.open(path, "w", **profile, count=count) as output:
        output.write(values)
        output.descriptions = descriptions
        output.update_tags(**tags)
    with rasterio.open(path) as reopened:
        if reopened.crs != profile["crs"] or reopened.transform != profile["transform"]:
            raise ValueError(f"Grid changed during write: {path}")
        if reopened.descriptions != descriptions or not np.array_equal(reopened.read(), values, equal_nan=True):
            raise ValueError(f"Raster readback mismatch: {path}")


def build_one(sample_id, manifest, metadata, output, *, scope="candidate common training only"):
    paths = {role: checked_path(manifest, metadata, role) for role in ("optical", "sar", "label")}
    with rasterio.open(paths["label"]) as label, rasterio.open(paths["optical"]) as rgb, rasterio.open(paths["sar"]) as sar:
        if label.shape != (256, 256) or label.crs.to_epsg() != 4326 or rgb.count != 4 or sar.count != 1:
            raise ValueError(f"Unexpected official raster layout for {sample_id}")
        label_values = label.read(1)
        label_valid = label.dataset_mask() != 0
        if not np.isin(label_values[label_valid], (0, 1)).all():
            raise ValueError(f"Unexpected label values for {sample_id}")
        optical, optical_valid = on_label_grid(rgb, label, [1, 2, 3])
        radar, radar_valid = on_label_grid(sar, label, [1])
        common = optical_valid & radar_valid & label_valid
        if not common.any():
            raise ValueError(f"Empty common valid support for {sample_id}")
        pixels = np.concatenate((optical, radar))
        pixels[:, ~common] = np.nan
        if not np.isfinite(pixels[:, common]).all() or not np.isnan(pixels[:, ~common]).all():
            raise ValueError(f"Raster validity invariant failed for {sample_id}")
        profile = dict(driver="GTiff", width=label.width, height=label.height,
                       transform=label.transform, crs=label.crs, compress="deflate")
        shape_pixels = label.width * label.height
        grid = {"crs": str(label.crs), "transform": tuple(label.transform)[:6]}
    inputs = output / f"{sample_id}_input_dn.tif"
    valid_mask = output / f"{sample_id}_valid.tif"
    tags = {"sample_id": sample_id, "source": "APMCM2026 Attachment 1",
            "target_grid": "official label affine", "scope": scope,
            "label_semantics": "UNKNOWN", "alignment": "header-based"}
    write_and_check(inputs, {**profile, "dtype": "float32", "nodata": np.nan}, pixels, BANDS, tags)
    write_and_check(valid_mask, {**profile, "dtype": "uint8", "nodata": None},
                    common.astype(np.uint8)[None], ("common_valid_0_1",), tags)
    return {"sample_id": sample_id, "input_path": inputs.name, "valid_path": valid_mask.name,
            "official_label_path": str(paths["label"]), "label_sha256": metadata["label"]["sha256"],
            "input_sha256": digest(inputs), "valid_sha256": digest(valid_mask),
            "crs": grid["crs"], "transform": json.dumps(grid["transform"]),
            "pixel_count": shape_pixels, "optical_valid_pixels": int(optical_valid.sum()),
            "sar_valid_pixels": int(radar_valid.sum()), "label_valid_pixels": int(label_valid.sum()),
            "common_valid_pixels": int(common.sum()), "common_valid_fraction": float(common.mean()),
            "label_semantics": "UNKNOWN"}


def create(audit, candidate_a, candidate_b, output):
    manifest_path = audit / "manifest.csv"
    metadata_path = audit / "raster_metadata.jsonl"
    metadata = {str(row["sample_id"]): row for row in map(json.loads, metadata_path.read_text(encoding="utf8").splitlines())}
    manifest = keyed_csv(manifest_path)
    candidates = [keyed_csv(a) for a in (candidate_a, candidate_b)]
    audit_summary = json.loads((audit / "attachment_audit.json").read_bytes())
    if audit_summary["archive_sha256"] != OFFICIAL_ARCHIVE_SHA256 or audit_summary["files_verified_against_tar"] != 3000:
        raise ValueError("Expected completed audit of the original official TAR")
    if len(manifest) != 1000 or any(rows.keys() != manifest.keys() for rows in [metadata, *candidates]):
        raise ValueError("Candidate IDs and official audit IDs must match")
    versions = [set(row["split_version"] for row in candidate.values()) for candidate in candidates]
    if any(len(v) != 1 or not next(iter(v)).endswith("_unlocked") for v in versions):
        raise ValueError("Expected one review-only version in each candidate")
    shared = sorted((i for i in manifest if all(c[i]["split"] == "train" for c in candidates)), key=int)
    if not shared:
        raise ValueError("Empty training intersection")
    output.mkdir(parents=True, exist_ok=False)
    result = [build_one(i, manifest[i], metadata[i], output) for i in shared]
    with (output / "manifest.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    summary = {
        "status": "VERIFIED_DIAGNOSTIC_CACHE", "used_only_common_candidate_training_ids": True,
        "official_tar_sha256": OFFICIAL_ARCHIVE_SHA256, "audit_manifest_sha256": digest(manifest_path),
        "candidate_basis": [{"version": next(iter(v)), "sha256": digest(p)}
                            for v, p in zip(versions, (candidate_a, candidate_b))],
        "sample_count": len(result), "read_back_rasters": len(result) * 2,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "valid_mask_value_counts": {
            "1": sum(i["common_valid_pixels"] for i in result),
            "0": sum(i["pixel_count"] - i["common_valid_pixels"] for i in result),
        },
        "full_common_valid_tiles": sum(i["common_valid_pixels"] == i["pixel_count"] for i in result),
        "lowest_common_valid": sorted(result, key=lambda i: i["common_valid_fraction"])[:5],
        "registration": "Metadata grid alignment only; physical residuals not verified",
        "normalization": "none; source digital numbers interpolated to label grid",
    }
    (output / "qc.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(f"Verified {len(result)} common training inputs, {len(result) * 2} raster readbacks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("candidate_a", type=Path)
    parser.add_argument("candidate_b", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    create(args.audit, args.candidate_a, args.candidate_b, args.output)
