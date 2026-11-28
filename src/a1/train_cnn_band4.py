"""Train and evaluate the candidate-A CNN with the raw fourth optical band."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "data/meta/attachment1_audit_v1"
SPLIT = ROOT / "data/meta/a1_preparation_v1/candidate_A_within_regions.csv"
RF = ROOT / "runs/a1_candidate_A_corrected_rf_v1"
BANDS = ("optical_1", "optical_2", "optical_3", "optical_4_assumed_nir", "post_sar_hh")
SEED = 42
WIDTH = 16
BATCH = 12
EPOCHS = 20
LEARNING_RATE = 0.001


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def save(path, values):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_bytes())


def prepare(run, partitions, *, drop_band4=False):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import reproject
    from replay_team_rf import cell_areas
    from prepare_a1_shared_train import OFFICIAL_ARCHIVE_SHA256, checked_path, digest, keyed_csv, on_label_grid
    from check_split import verify

    manifest_path = AUDIT / "manifest.csv"
    metadata_path = AUDIT / "raster_metadata.jsonl"
    audit = read_json(AUDIT / "attachment_audit.json")
    if audit["archive_sha256"] != OFFICIAL_ARCHIVE_SHA256 or audit["files_verified_against_tar"] != 3000:
        raise ValueError("Expected the audited official files")
    manifest = keyed_csv(manifest_path)
    metadata = {str(row["sample_id"]): row for row in map(json.loads, metadata_path.read_text().splitlines())}
    split = keyed_csv(SPLIT)
    if manifest.keys() != split.keys() or manifest.keys() != metadata.keys():
        raise ValueError("Sample IDs differ between audit and split")
    ids = {name: sorted(sid for sid in split if split[sid]["split"] == name)
           for name in ("train", "val", "test", "excluded")}
    if partitions == ("train", "val"):
        qc = verify(manifest_path, SPLIT, 2000)
        if qc["violations"] or read_json(RF / "run.json")["split_sha256"] != digest(SPLIT):
            raise ValueError("Expected the same verified candidate-A split as RF")
        run.mkdir(parents=True)
        (run / "tensors").mkdir()
        save(run / "split_qc.json", qc)
        save(run / "run.json", {
            "status": "RUNNING", "started_at_utc": timestamp(),
            "split_sha256": digest(SPLIT), "manifest_sha256": digest(manifest_path),
            "code_sha256": digest(__file__), "split_version": next(iter(split.values()))["split_version"],
            "split_sizes": {name: len(group) for name, group in ids.items()},
            "channels": (*BANDS[:3], "zeroed_optical_4", BANDS[4]) if drop_band4 else BANDS,
            "drop_band4": drop_band4,
            "band_4": ("Zeroed for matched RGB+SAR ablation" if drop_band4 else
                       "Raw optical DN; putative NIR; TIFF declares Alpha"),
            "optical_mask": "All four optical DN equal to zero; TIFF alpha validity bypassed",
            "radiometry": "Input DN / 255; invalid values filled with 0; no external data or weights",
            "label": "Official label 1; permanent-water labeling protocol unavailable",
            "model": "Early-fusion encoder-decoder using A2 research_torch convolution blocks and masked BCE + Dice",
            "epochs": EPOCHS, "batch_size": BATCH, "seed": SEED, "width": WIDTH,
            "learning_rate": LEARNING_RATE, "checkpoint_selection": "Minimum masked validation BCE + Dice",
        })
    else:
        if not (run / "frozen_threshold.json").is_file():
            raise ValueError("Freeze validation threshold before reading any test raster")
        config = read_json(run / "run.json")
        if config["split_sha256"] != digest(SPLIT):
            raise ValueError("Split changed since training")
        drop_band4 = config.get("drop_band4", False)
    for name in partitions:
        start = monotonic()
        folder = run / "tensors" / name
        folder.mkdir()
        shape = (len(ids[name]), 256, 256)
        x = np.lib.format.open_memmap(folder / "x.npy", mode="w+", dtype=np.float16,
                                       shape=(shape[0], len(BANDS), *shape[1:]))
        y = np.lib.format.open_memmap(folder / "y.npy", mode="w+", dtype=np.uint8, shape=shape)
        valid = np.lib.format.open_memmap(folder / "valid.npy", mode="w+", dtype=np.uint8, shape=shape)
        area = np.empty((shape[0], shape[1]), dtype=np.float64) if name != "train" else None
        for index, sid in enumerate(ids[name]):
            paths = {role: checked_path(manifest[sid], metadata[sid], role)
                     for role in ("optical", "sar", "label")}
            with rasterio.open(paths["label"]) as ref, rasterio.open(paths["optical"]) as opt, rasterio.open(paths["sar"]) as sar:
                if ref.shape != shape[1:] or opt.count != 4 or sar.count != 1:
                    raise ValueError(f"Unexpected raster layout for {sid}")
                optical = opt.read().astype(np.float32)
                source_valid = np.any(optical != 0, axis=0)
                optical[:, ~source_valid] = np.nan
                aligned = np.full((4, *ref.shape), np.nan, dtype=np.float32)
                coverage = np.zeros(ref.shape, dtype=np.uint8)
                geometry = dict(src_transform=opt.transform, src_crs=opt.crs,
                                dst_transform=ref.transform, dst_crs=ref.crs)
                reproject(optical, aligned, **geometry, src_nodata=np.nan, dst_nodata=np.nan,
                          resampling=Resampling.bilinear)
                reproject(source_valid.astype(np.uint8), coverage, **geometry,
                          resampling=Resampling.nearest)
                radar, radar_valid = on_label_grid(sar, ref, [1])
                support = (coverage != 0) & np.isfinite(aligned).all(axis=0) & radar_valid & (ref.dataset_mask() != 0)
                label = ref.read(1)
                if not support.any() or not np.isin(label[support], (0, 1)).all():
                    raise ValueError(f"Bad label or empty support for {sid}")
                values = np.concatenate((aligned, radar))
                if drop_band4:
                    values[3] = 0
                x[index] = np.where(support, values / 255.0, 0)
                y[index] = support & (label == 1)
                valid[index] = support
                if area is not None:
                    area[index] = cell_areas(ref)[:, 0]
        for tensor in (x, y, valid):
            tensor.flush()
        if area is not None:
            np.save(folder / "area.npy", area)
        save(folder / "ids.json", ids[name])
        print(f"{name}: aligned {len(ids[name])} official tiles in {monotonic() - start:.1f}s", flush=True)


def gpu(run, mode):
    import torch
    from torch import nn

    sys.path.insert(0, str(ROOT / "src/a2"))
    from research_torch import block, loss_for, up

    class CNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.high = block(len(BANDS), WIDTH, stride=2)
            self.middle = block(WIDTH, WIDTH * 2, stride=2)
            self.context = block(WIDTH * 2, WIDTH * 3, stride=2)
            self.decode_low = block(WIDTH * 5, WIDTH * 2)
            self.decode_high = block(WIDTH * 3, WIDTH)
            self.head = nn.Sequential(nn.Conv2d(WIDTH + len(BANDS), WIDTH, 3, padding=1),
                                      nn.SiLU(), nn.Conv2d(WIDTH, 1, 1))

        def forward(self, x):
            high = self.high(x)
            middle = self.middle(high)
            context = self.context(middle)
            z = self.decode_low(torch.cat((up(context, middle), middle), dim=1))
            z = self.decode_high(torch.cat((up(z, high), high), dim=1))
            return self.head(torch.cat((up(z, x), x), dim=1))[:, 0]

    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0")
    model = CNN().to(device)
    checkpoint = run / "cnn.pt"

    def tensors(name):
        folder = run / "tensors" / name
        return [torch.from_numpy(np.load(folder / f"{key}.npy", allow_pickle=False)).to(device)
                for key in ("x", "y", "valid")]

    def forward(values):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            return model(values).float()

    def predict(name, data):
        model.eval()
        scores = []
        with torch.inference_mode():
            for values in data[0].split(BATCH):
                scores.append(forward(values).sigmoid().cpu().numpy())
        scores = np.concatenate(scores)
        if not np.isfinite(scores).all():
            raise FloatingPointError(f"Non-finite {name} predictions")
        np.save(run / f"{name}_scores.npy", scores)
        print(f"{name}: scored {len(scores)} tiles", flush=True)

    if mode == "test":
        if not (run / "frozen_threshold.json").is_file():
            raise ValueError("Evaluate validation before scoring test")
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        predict("test", tensors("test"))
        return

    training = tensors("train")
    validation = tensors("val")
    positive = int(training[1].sum())
    negative = int(training[2].sum()) - positive
    if min(positive, negative) <= 0:
        raise ValueError("Training needs both label classes")
    weight = torch.tensor(np.clip(np.sqrt(negative / positive), 1, 4), device=device, dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    generator = torch.Generator().manual_seed(SEED)
    history = []
    best = float("inf")
    training_start = monotonic()
    print(f"Training on {torch.cuda.get_device_name()}, {len(training[0])} tiles, {EPOCHS} epochs", flush=True)
    for epoch in range(1, EPOCHS + 1):
        start = monotonic()
        model.train()
        train_losses = []
        order = torch.randperm(len(training[0]), generator=generator).to(device)
        for index in order.split(BATCH):
            x, y, mask = (t[index] for t in training)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for(forward(x), y.float(), mask.float(), None, None, weight, {}, False, False)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.detach())
        train_loss = float(torch.stack(train_losses).mean())
        model.eval()
        totals = torch.zeros(4, device=device)
        with torch.inference_mode():
            for x, y, mask in zip(*(tensor.split(BATCH) for tensor in validation)):
                logits = forward(x)
                loss = loss_for(logits, y.float(), mask.float(), None, None, weight, {}, False, False)
                predicted = (logits > 0) & mask.bool()
                observed = y.bool()
                totals[0] += loss * len(x)
                totals[1] += (predicted & observed).sum()
                totals[2] += (predicted | observed).sum()
                totals[3] += len(x)
        loss_sum, intersection, union, n_val = totals.tolist()
        val_loss = loss_sum / n_val
        if not np.isfinite([train_loss, val_loss]).all():
            raise FloatingPointError("Non-finite training or validation loss")
        row = dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss,
                   val_iou_at_05=intersection / max(union, 1), seconds=monotonic() - start)
        history.append(row)
        if val_loss < best:
            best = val_loss
            best_epoch = epoch
            torch.save(model.state_dict(), checkpoint)
        save(run / "training_history.json", history)
        print(f"Epoch {epoch}/{EPOCHS}: {row['seconds']:.1f}s train={train_loss:.4f} "
              f"val={val_loss:.4f} IoU@.5={row['val_iou_at_05']:.4f} best={best_epoch}", flush=True)
    save(run / "training.json", {
        "best_epoch": best_epoch, "elapsed_seconds": monotonic() - training_start,
        "gpu": torch.cuda.get_device_name(), "torch_version": torch.__version__,
        "positive_weight": float(weight), "training_valid_pixels": negative + positive,
    })
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    predict("val", validation)


def evaluate(run, name):
    import rasterio
    from replay_team_rf import aggregate, measure
    from prepare_a1_shared_train import digest, keyed_csv, write_and_check

    folder = run / "tensors" / name
    ids = read_json(folder / "ids.json")
    observed = np.load(folder / "y.npy", mmap_mode="r")
    support = np.load(folder / "valid.npy", mmap_mode="r")
    areas = np.load(folder / "area.npy")
    scores = np.load(run / f"{name}_scores.npy", mmap_mode="r")
    manifest = keyed_csv(AUDIT / "manifest.csv")
    frozen = run / "frozen_threshold.json"
    if name == "val":
        truth = (observed * areas[:, :, None]).sum(axis=(1, 2))
        curve = []
        for threshold in np.arange(0.10, 0.901, 0.025).round(3):
            pred = (scores >= threshold) & support.astype(bool)
            estimated = (pred * areas[:, :, None]).sum(axis=(1, 2))
            intersection = np.count_nonzero(pred & observed.astype(bool))
            union = np.count_nonzero(pred | observed.astype(bool))
            curve.append(dict(threshold=float(threshold), mae_m2=float(np.abs(estimated - truth).mean()),
                              iou=intersection / union))
        optimal = min(curve, key=lambda row: (row["mae_m2"], -row["iou"], abs(row["threshold"] - 0.5)))
        save(frozen, {"threshold": optimal["threshold"], "selection": "Minimum validation per-tile WGS84 area MAE",
                      "checkpoint_sha256": digest(run / "cnn.pt"), "validation_curve": curve,
                      "frozen_at_utc": timestamp()})
    threshold = read_json(frozen)["threshold"]
    if read_json(frozen)["checkpoint_sha256"] != digest(run / "cnn.pt"):
        raise ValueError("Checkpoint changed after selecting the threshold")
    drop_band4 = read_json(run / "run.json").get("drop_band4", False)
    band_4_tag = "zeroed" if drop_band4 else "putative_NIR"
    destination = run / name
    destination.mkdir()
    rows = []
    for index, sid in enumerate(ids):
        valid = support[index].astype(bool)
        label = observed[index].astype(bool)
        prediction = scores[index] >= threshold
        area = np.broadcast_to(areas[index, :, None], label.shape)
        with rasterio.open(manifest[sid]["label_path"]) as ref, rasterio.open(RF / name / f"{sid}.tif") as rf:
            if ref.transform != rf.transform or ref.crs != rf.crs:
                raise ValueError(f"Mismatched comparison grid for {sid}")
            profile = dict(driver="GTiff", width=ref.width, height=ref.height, crs=ref.crs,
                           transform=ref.transform, dtype="float32", nodata=np.nan, compress="deflate")
            shared = valid & (rf.read(4) == 1)
            baseline = rf.read(2) == 1
        for model, result, mask in (("cnn", prediction, valid), ("cnn_shared", prediction, shared),
                                    ("rf_shared", baseline, shared)):
            rows.append(measure(sid, name, model, result, label, mask, area))
        values = np.stack((np.where(valid, scores[index], np.nan),
                           np.where(valid, prediction, np.nan), valid)).astype(np.float32)
        write_and_check(destination / f"{sid}.tif", profile, values,
                        ("cnn_score", "cnn_label1", "common_valid"),
                        {"sample_id": sid, "split": name, "optical_band_4": band_4_tag,
                         "threshold": threshold, "label_semantics": "UNKNOWN"})
    with (run / f"{name}_per_tile_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for model in ("cnn", "cnn_shared", "rf_shared"):
        selected = [r for r in rows if r["model"] == model]
        metrics = aggregate(selected)
        metrics["f1"] = 2 * metrics["iou"] / (1 + metrics["iou"])
        metrics["wape"] = sum(r["absolute_error_m2"] for r in selected) / metrics["label_m2"]
        summary[model] = metrics
    save(run / f"{name}_summary.json", summary)
    print(f"{name}: exported and checked {len(ids)} prediction rasters", flush=True)
    if name == "test":
        config = read_json(run / "run.json")
        finished = timestamp()
        elapsed = (datetime.fromisoformat(finished) - datetime.fromisoformat(config["started_at_utc"])).total_seconds()
        save(run / "summary.json", {"val": read_json(run / "val_summary.json"), "test": summary})
        config.update(status="COMPLETED", completed_at_utc=finished, elapsed_seconds=elapsed,
                      model_sha256=digest(run / "cnn.pt"), threshold=threshold,
                      evaluation_code_sha256=digest(__file__))
        save(run / "run.json", config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit", "validate", "prepare-test", "test", "report"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--drop-band4", action="store_true",
                        help="Zero optical band 4 without changing the CNN or the valid mask")
    args = parser.parse_args()
    if args.drop_band4 and args.stage != "prepare":
        parser.error("--drop-band4 is configured during prepare")
    if args.stage == "prepare":
        prepare(args.output, ("train", "val"), drop_band4=args.drop_band4)
    elif args.stage == "prepare-test":
        prepare(args.output, ("test",))
    elif args.stage in ("fit", "test"):
        gpu(args.output, args.stage)
    else:
        evaluate(args.output, "val" if args.stage == "validate" else "test")

