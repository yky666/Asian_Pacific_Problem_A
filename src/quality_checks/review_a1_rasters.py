"""Create diagnostic views from the official attachment without changing the rasters."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject


def aligned(source, ref, indexes):
    output = []
    for index in indexes:
        values = source.read(index).astype("float32")
        values[source.dataset_mask() == 0] = np.nan
        dst, _ = reproject(
            source=values, destination=np.full(ref.shape, np.nan, dtype="float32"),
            src_transform=source.transform, src_crs=source.crs, src_nodata=np.nan,
            dst_transform=ref.transform, dst_crs=ref.crs, dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
        output.append(dst)
    return np.stack(output)


def plot_align(axis, values, label, image_type):
    if image_type == "rgb":
        axis.imshow(np.moveaxis(np.clip(np.nan_to_num(values) / 255, 0, 1), 0, 2))
    else:
        axis.imshow(values[0], vmin=15, vmax=180, cmap="gray")
    if label.min() != label.max():
        overlay = np.zeros((*label.shape, 4), dtype=np.float32)
        overlay[label == 1] = [1, 0.43, 0.13, 0.23]
        axis.imshow(overlay)
        axis.contour(label, levels=[0.5], colors=["#ff7043"], linewidths=0.48)
    axis.set_axis_off()


def render(rows, out, show_unaligned):
    ncols = 4 if show_unaligned else 3
    fig, axes = plt.subplots(len(rows), ncols, figsize=(2.9 * ncols, 2.5 * len(rows)),
                             squeeze=False, layout="compressed")
    for row, panels in zip(rows, axes):
        with ExitStack() as stack:
            rgb, sar, ref = [stack.enter_context(rasterio.open(row[role]["path"]))
                             for role in ("optical", "sar", "label")]
            label = ref.read(1)
            if show_unaligned:
                specs = [(rgb.read([1, 2, 3]), "rgb", "RGB raw indices"),
                         (aligned(rgb, ref, [1, 2, 3]), "rgb", "RGB on label grid"),
                         (sar.read([1]), "sar", "SAR raw indices"),
                         (aligned(sar, ref, [1]), "sar", "SAR on label grid")]
                for axis, (values, role, name) in zip(panels, specs):
                    plot_align(axis, values, label, role)
                    axis.set_title(f'{row["sample_id"]}  {name}', fontsize=9)
            else:
                visual = aligned(rgb, ref, [1, 2, 3])
                plot_align(panels[0], visual, np.zeros_like(label), "rgb")
                plot_align(panels[1], visual, label, "rgb")
                plot_align(panels[2], aligned(sar, ref, [1]), label, "sar")
                for axis, title in zip(panels, ("Pre-event RGB", "RGB + label 1", "Post-event SAR + label 1")):
                    axis.set_title(f'{row["sample_id"]}  {title}', fontsize=9)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def review(metadata, config, output):
    rows = [json.loads(line) for line in metadata.read_text(encoding="utf-8").splitlines()]
    by_id = {row["sample_id"]: row for row in rows}
    anomalous = []
    for row in rows:
        label = row["label"]
        dx, _, _, _, dy, _ = label["transform"]
        spacing_difference = abs(dx / row["optical"]["transform"][0] - 1)
        if spacing_difference <= config["label_grid_spacing_outlier_relative"]:
            continue
        info = {"sample_id": row["sample_id"], "labels_1": label["value_counts"].get("1", 0),
                "label_transform": label["transform"], "label_bbox": label["bounds"],
                "label_x_pixel_size_difference_fraction": spacing_difference}
        for role in ("optical", "sar"):
            layer = row[role]
            info[role + "_transform"] = layer["transform"]
            info[role + "_corner_offsets_label_pixels"] = {
                "west": (layer["bounds"][0] - label["bounds"][0]) / dx,
                "east": (layer["bounds"][2] - label["bounds"][2]) / dx,
                "north": (layer["bounds"][3] - label["bounds"][3]) / abs(dy),
                "south": (layer["bounds"][1] - label["bounds"][1]) / abs(dy),
            }
        anomalous.append(info)
    output.mkdir(parents=True, exist_ok=True)
    (output / "registration_outliers.json").write_text(json.dumps(anomalous, indent=2), encoding="utf-8")
    render([by_id[s] for s in config["registration_ids"]], output / "registration_review.png", True)
    ids = config["label_review_ids"]
    for index in range(0, len(ids), 5):
        render([by_id[s] for s in ids[index:index + 5]], output / f"label_review_{index // 5 + 1}.png", False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    review(args.metadata, json.loads(args.config.read_bytes()), args.output)
