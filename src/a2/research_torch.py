"""CUDA tensor worker for the A2 dual-stream research comparison."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


ARMS = {"p0": (False, False, False), "p1": (True, False, False),
        "w1": (True, True, False), "area1": (True, False, True)}


def block(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride=stride, padding=1, bias=False),
                         nn.GroupNorm(4, b), nn.SiLU(),
                         nn.Conv2d(b, b, 3, padding=1, bias=False), nn.GroupNorm(4, b), nn.SiLU())


def up(x, target):
    return F.interpolate(x, size=target.shape[-2:], mode="bilinear", align_corners=False)


class Fusion(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.optical = block(6, width, stride=2)
        self.radar = block(2, width, stride=2)
        self.middle = block(width * 2, width * 2, stride=2)
        self.context = block(width * 2, width * 3, stride=2)
        self.decode_low = block(width * 5, width * 2)
        self.decode_high = block(width * 4, width)
        self.prediction = nn.Sequential(nn.Conv2d(width + 7, width, 3, padding=1), nn.SiLU(),
                                        nn.Conv2d(width, 1, 1))

    def forward(self, x):
        rgb = self.optical(torch.cat((x[:, :3], x[:, 4:7]), 1))
        sar = self.radar(torch.cat((x[:, 3:4], x[:, 7:8]), 1))
        high = torch.cat((rgb, sar), 1)
        mid = self.middle(high)
        z = self.decode_low(torch.cat((up(self.context(mid), mid), mid), 1))
        z = self.decode_high(torch.cat((up(z, high), high), 1))
        return self.prediction(torch.cat((up(z, x), x[:, :7]), 1))[:, 0]


def loss_for(logits, y, valid, area, inputs, pos_weight, cfg, adaptive, penalize_area):
    weights = 1.0
    if adaptive:
        water_inside, shoreline = inputs[:, 5], inputs[:, 6]
        interior_gain, shoreline_gain = cfg.get("split_weight_gains", (None, None))
        if interior_gain is None or interior_gain == shoreline_gain:
            gain = cfg["adaptive_weight_gain"] if interior_gain is None else interior_gain
            weights = 1 + gain * ((1 - y) * water_inside ** 2 + y * shoreline)
        else:
            weights = 1 + interior_gain * (1 - y) * water_inside ** 2 + shoreline_gain * y * shoreline
    pointwise = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight, reduction="none")
    bce = (pointwise * valid * weights).sum() / (valid * weights).sum().clamp_min(1)
    estimate, target = logits.sigmoid() * valid, y * valid
    numerator = 2 * (estimate * target).sum((1, 2)) + 1
    denominator = estimate.sum((1, 2)) + target.sum((1, 2)) + 1
    total = bce + (1 - numerator / denominator).mean()
    if penalize_area:
        error = ((logits.sigmoid() - y) * valid * area).sum((1, 2)).abs()
        scale = (valid * area).sum((1, 2)).clamp_min(1)
        total += cfg["area_weight"] * (error / scale).mean()
    return total


def read(path, device):
    return torch.from_numpy(np.load(path, allow_pickle=False)).to(device)


def hide_water(x):
    x = x.clone()
    x[:, 4:7] = 0
    return x


def predict(net, x, use_water, batch_size):
    net.eval()
    pieces = []
    with torch.inference_mode():
        for batch in x.split(batch_size):
            with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
                prediction = net(batch if use_water else hide_water(batch))
            pieces.append(prediction.float().sigmoid().cpu().numpy())
    return np.concatenate(pieces)


def worker(mode, inputs, output, cfg):
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"A2 research worker {mode} on {device}", flush=True)
    if device.type == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = True
    if mode == "fit":
        arrays = [read(inputs / f"{name}.npy", device) for name in ("train_x", "train_y", "train_valid", "train_area")]
        x, y, valid, areas = arrays
        pweight = torch.sqrt(((1 - y) * valid).sum() / (y * valid).sum()).clamp(1, 4)
        x_eval = read(inputs / "val_x.npy", device)
    else:
        x_eval = read(inputs / "test_x.npy", device)
    history = []
    for arm in cfg["arm_order"]:
        arm_cfg = cfg
        if arm in cfg.get("split_weight_arms", {}):
            arm_cfg = {**cfg, "split_weight_gains": cfg["split_weight_arms"][arm]}
            use_water, adaptive, area_loss = True, True, False
        else:
            use_water, adaptive, area_loss = ARMS[arm]
        torch.manual_seed(cfg["seed"])
        net = Fusion(cfg["channels"]).to(device)
        path = output / f"{arm}.pt"
        if mode == "fit":
            perm = torch.Generator().manual_seed(cfg["seed"])
            optimizer = torch.optim.AdamW(net.parameters(), lr=cfg["learning_rate"])
            for epoch in range(1, cfg["epochs"] + 1):
                net.train()
                observed = []
                for batch in torch.randperm(len(x), generator=perm).split(cfg["batch_size"]):
                    i = batch.to(device)
                    pixels = x[i]
                    if not use_water:
                        pixels[:, 4:7] = 0
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        pred = net(pixels)
                    loss = loss_for(pred.float(), y[i], valid[i], areas[i], pixels, pweight, arm_cfg, adaptive, area_loss)
                    loss.backward()
                    optimizer.step()
                    observed.append(loss.detach())
                value = float(torch.stack(observed).mean().cpu())
                if not np.isfinite(value):
                    raise FloatingPointError(f"{arm} produced a non-finite loss")
                history.append({"arm": arm, "epoch": epoch, "training_loss": value})
                print(f"{arm} epoch {epoch}/{cfg['epochs']} loss {value:.5f}", flush=True)
            torch.save(net.state_dict(), path)
        else:
            net.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        tag = "val" if mode == "fit" else "test"
        np.save(output / f"{arm}_{tag}_scores.npy", predict(net, x_eval, use_water, cfg["batch_size"]))
    if mode == "fit":
        (output / "torch_environment.json").write_text(json.dumps({
            "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
            "device": str(device), "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
            "pixel_positive_weight": float(pweight.cpu()), "history": history,
        }, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "test"))
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    worker(args.mode, args.inputs, args.output, json.loads(args.config.read_bytes()))
