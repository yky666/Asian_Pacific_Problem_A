"""Replay frozen A2 fusion on aligned A3 inputs under declared transfer scenarios."""

import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def transfer_sar(hh, valid, training):
    sample = np.load(training, mmap_mode="r", allow_pickle=False)
    reference = sample[:, 3, ::8, ::8][sample[:, 7, ::8, ::8] == 1]
    event = np.log1p(hh[valid])
    p = np.linspace(.01, .99, 99)
    src, tgt = np.quantile(event, p), np.quantile(reference, p)
    if np.ptp(src) <= 0 or np.ptp(tgt) <= 0:
        raise ValueError("Insufficient SAR contrast for the transfer scenarios")
    unique, idx = np.unique(src, return_index=True)
    outputs = {
        "quantiles": np.interp(np.log1p(hh), unique, tgt[idx]),
        "log_linear": np.clip(tgt[0] + (np.log1p(hh) - src[0]) * (tgt[-1] - tgt[0]) / (src[-1] - src[0]), 0, 1),
    }
    return outputs, {"percentiles": p.tolist(), "event_log_dn": src.tolist(),
                     "training_hh_0_1": tgt.tolist(), "training_pixels": int(reference.size)}


def tiled_predict(net, array, valid, gpu):
    import torch

    size, step = 256, 176
    height, width = valid.shape
    rows = sorted({*range(0, height-size+1, step), height-size})
    cols = sorted({*range(0, width-size+1, step), width-size})
    taper = np.maximum(np.outer(np.hanning(size), np.hanning(size)), .02).astype("float32")
    windows = [(r, c) for r in rows for c in cols if valid[r:r+size, c:c+size].any()]
    total = np.zeros_like(valid, dtype="float32")
    weight = np.zeros_like(total)
    with torch.inference_mode():
        for start in range(0, len(windows), 12):
            coords = windows[start:start+12]
            chips = np.stack([array[:, r:r+size, c:c+size] for r, c in coords])
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16) if gpu.type == "cuda" else nullcontext():
                result = net(torch.from_numpy(chips).to(gpu)).float().sigmoid().cpu().numpy()
            for (r, c), scores in zip(coords, result):
                sl = np.s_[r:r+size, c:c+size]
                total[sl] += scores*taper
                weight[sl] += taper
    if np.any(weight[valid] == 0):
        raise ValueError("Tiled inference missed part of the common valid area")
    return np.divide(total, weight, out=np.full_like(total, np.nan), where=valid)


def write(path, profile, array, descriptions, nodata):
    import rasterio

    array = np.asarray(array)
    with rasterio.open(path, "w", **{**profile, "dtype": array.dtype.name, "count": len(array), "nodata": nodata}) as ds:
        ds.write(array)
        ds.descriptions = descriptions


def worker(archive, arm, tensor, output):
    import torch

    from research_torch import Fusion

    settings = json.loads((archive/"config.json").read_bytes())
    gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    net = Fusion(settings["channels"]).to(gpu)
    net.load_state_dict(torch.load(archive/f"{arm}.pt", map_location=gpu, weights_only=True))
    array = np.load(tensor, allow_pickle=False)
    np.save(output, tiled_predict(net.eval(), array, array[7] == 1, gpu))


def predict_in_worker(python, archive, arm, inputs):
    with TemporaryDirectory(prefix="hengzhou_fusion_") as tmp:
        tensor = Path(tmp)/"tensor.npy"
        output = Path(tmp)/"predictions.npy"
        np.save(tensor, inputs.astype("float32"))
        subprocess.run([str(python), str(Path(__file__).resolve()), "--worker", str(archive),
                        arm, str(tensor), str(output)], check=True)
        return np.load(output, allow_pickle=False)


def run(grid, archive, out, python):
    import joblib
    import rasterio

    from water_evidence import water_inputs

    out.mkdir(parents=True, exist_ok=False)
    with rasterio.open(grid) as source:
        inp = source.read()
        profile = source.profile
    rgb, hh, dates, scl, frame, valid = inp[:3], inp[3], inp[4], inp[5], inp[6] == 1, inp[7] == 1
    scenario_sar, transform_log = transfer_sar(hh, frame & np.isfinite(hh), archive/"tensors/train_x.npy")
    cutoffs = json.loads((archive/"frozen_before_candidate_test.json").read_bytes())["thresholds"]
    prior = joblib.load(archive/"water_evidence.joblib")
    names, scores, masks, result = [], [], [], {}
    for white in (.30, .50):
        encoded = np.where(valid, np.clip(rgb/white, 0, 1), 0)
        evidence = water_inputs(prior, encoded*255, valid)
        for mapping, radar in scenario_sar.items():
            arms = ("p1", "p0") if white == .30 and mapping == "quantiles" else ("p1",)
            for arm in arms:
                inputs = np.concatenate((encoded, np.where(valid, radar, 0)[None],
                                         evidence if arm == "p1" else np.zeros_like(evidence), valid[None]))
                pred = predict_in_worker(python, archive, arm, inputs)
                mask = valid & (pred > cutoffs[arm])
                name = f"{arm}_{mapping}_{white:.2f}"
                names.append(name)
                scores.append(pred)
                masks.append(np.where(valid, mask, 255).astype("uint8"))
                result[name] = {"frozen_cutoff": cutoffs[arm], "positive_pixels": int(mask.sum()),
                                "positive_area_km2": int(mask.sum())/10000, "fraction_of_common_valid": float(mask.sum()/valid.sum()),
                                "positive_inside_scl_water_proxy": int((mask & (scl == 6)).sum())}
    p1_votes = np.sum([m == 1 for n, m in zip(names, masks) if n.startswith("p1")], axis=0)
    write(out/"new_flood_scores.tif", profile, np.asarray(scores, dtype="float32"), tuple(names), np.nan)
    write(out/"new_flood_mask.tif", profile, np.asarray(masks, dtype="uint8"), tuple(names), 255)
    write(out/"data_and_agreement.tif", profile, np.stack((np.where(frame, valid, 255),
        np.where(frame, dates, 255), np.where(valid, p1_votes, 255),
        np.where(valid, scl == 6, 255))).astype("uint8"),
        ("common_valid", "pre_optical_date_index", "p1_positive_scenarios_0_to_4", "pre_scl_water_proxy"), 255)
    report = {"status": "EXPLORATORY_NO_TARGET_LABELS", "grid_sha256": digest(grid),
              "model_sha256": {arm: digest(archive/f"{arm}.pt") for arm in ("p0", "p1")},
              "prior_sha256": digest(archive/"water_evidence.joblib"), "source_calibration": transform_log,
              "common_valid_pixels": int(valid.sum()), "missing_pixels": int((frame & ~valid).sum()),
              "independent_water_truth": None, "net_area_change_km2": None, "scenarios": result,
              "all_p1_positive_km2": int((p1_votes == 4).sum())/10000,
              "any_p1_positive_km2": int((p1_votes > 0).sum())/10000}
    (out/"report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key:value for key,value in report.items() if key != "source_calibration"}, indent=2))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        _, _, archive, arm, tensor, output = sys.argv
        worker(Path(archive), arm, Path(tensor), Path(output))
        sys.exit(0)
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("grid", "archive", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--gpu-python", type=Path, default=Path(sys.executable))
    a = p.parse_args()
    run(a.grid, a.archive, a.out, a.gpu_python)
