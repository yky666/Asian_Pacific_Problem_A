"""Verify A1 and A2 holdout preprocessing support against the official tar."""

import argparse
from contextlib import ExitStack
import csv
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.warp import reproject

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from prepare_a1_shared_train import OFFICIAL_ARCHIVE_SHA256, digest, keyed_csv, on_label_grid


def cnn_optical_support(optical, label):
    # The archived A1 CNN bypasses the TIFF alpha mask.
    values = optical.read().astype(np.float32)
    source_valid = np.any(values != 0, axis=0)
    values[:, ~source_valid] = np.nan
    aligned = np.full((4, *label.shape), np.nan, dtype=np.float32)
    coverage = np.zeros(label.shape, dtype=np.uint8)
    geometry = dict(
        src_transform=optical.transform, src_crs=optical.crs,
        dst_transform=label.transform, dst_crs=label.crs,
    )
    reproject(values, aligned, **geometry, src_nodata=np.nan, dst_nodata=np.nan,
              resampling=Resampling.bilinear)
    reproject(source_valid.astype(np.uint8), coverage, **geometry, resampling=Resampling.nearest)
    return (coverage != 0) & np.isfinite(aligned).all(axis=0)


def compare(archive_path, split_path, metrics_path):
    hash_value = digest(archive_path)
    if hash_value != OFFICIAL_ARCHIVE_SHA256:
        raise ValueError("Input is not the archived official Attachment 1 tar")
    split = keyed_csv(split_path)
    test_ids = sorted(sid for sid, row in split.items() if row["split"] == "test")
    with metrics_path.open(encoding="utf-8-sig", newline="") as stream:
        archived = {row["sample_id"]: row for row in csv.DictReader(stream) if row["model"] == "cnn"}
    if len(test_ids) != 164 or test_ids != sorted(archived):
        raise ValueError("Comparison split differs from the 164 archived A1 holdout IDs")

    label_pixels = valid_pixels = 0
    suffixes = (
        "label information/label_{}.tif",
        "pre-disaster optical images/before_s2_{}.TIF",
        "post-disaster SAR images/after_gf3_hh_{}.TIF",
    )
    with tarfile.open(archive_path) as archive:
        for sid in test_ids:
            with ExitStack() as stack:
                rasters = []
                for pattern in suffixes:
                    name = f"Attachment 1 Model Training Dataset/{pattern.format(sid)}"
                    source = stack.enter_context(archive.extractfile(name))
                    memory = stack.enter_context(MemoryFile(source.read()))
                    rasters.append(stack.enter_context(memory.open()))
                label, optical, radar = rasters
                _, sar_valid = on_label_grid(radar, label, [1])
                _, rgb_valid = on_label_grid(optical, label, [1, 2, 3])
                valid = sar_valid & (label.dataset_mask() != 0)
                a1 = valid & cnn_optical_support(optical, label)
                a2 = valid & rgb_valid
                if not np.array_equal(a1, a2):
                    raise ValueError(f"A1 CNN and A2 RGB+SAR supports differ on tile {sid}")
                n = int(a1.sum())
                positives = int((a1 & (label.read(1) == 1)).sum())
                row = archived[sid]
                if n != int(row["valid_px"]) or positives != int(row["tp"]) + int(row["fn"]):
                    raise ValueError(f"Reference counts differ from archived A1 on tile {sid}")
                valid_pixels += n
                label_pixels += positives
    return {
        "attachment_sha256": hash_value,
        "candidate_split_sha256": digest(split_path),
        "archived_a1_tile_metrics_sha256": digest(metrics_path),
        "holdout_tiles": len(test_ids),
        "pixelwise_support_agreement_tiles": len(test_ids),
        "total_valid_pixels": valid_pixels,
        "reference_positive_pixels": label_pixels,
        "scope": "Reconstructed holdout masks only. No archived A2 scores were read.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "split", "a1_metrics", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = compare(args.archive, args.split, args.a1_metrics)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
