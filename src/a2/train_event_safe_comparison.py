"""Run one P1 training or inference stage of the attachment/GEOID comparison."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from research_torch import Fusion, loss_for, predict


def fit(model, source, cfg, device, epochs, positive_weight):
    data = [np.load(source/f"train_{key}.npy", mmap_mode="r") for key in ("x", "y", "valid")]
    if len({len(a) for a in data}) != 1 or not len(data[0]):
        raise ValueError("Incomplete training inputs")
    weight = torch.tensor(positive_weight, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"])
    order = torch.Generator().manual_seed(cfg["seed"])
    loss_history = []
    for epoch in range(epochs):
        model.train()
        total = 0.0
        steps = 0
        for batch in torch.randperm(len(data[0]), generator=order).split(cfg["batch_size"]):
            x, y, valid = (torch.from_numpy(a[batch.numpy()].astype("float32")).to(device) for a in data)
            if valid.sum().item() == 0:
                continue
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type=="cuda"):
                prediction = model(x)
            loss = loss_for(prediction.float(), y, valid, None, x, weight, cfg, False, False)
            loss.backward()
            optimizer.step()
            total += loss.detach().item()
            steps += 1
        mean = total/steps
        if not np.isfinite(mean):
            raise FloatingPointError("Non-finite training loss")
        row = {"epoch": epoch+1, "updates": steps, "loss": mean}
        loss_history.append(row)
        print(json.dumps(row), flush=True)
    return loss_history


def main(a):
    cfg = json.loads((a.archive/"config.json").read_bytes())
    frozen = json.loads((a.archive/"frozen_before_candidate_test.json").read_bytes())
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(cfg["seed"])
    model = Fusion(cfg["channels"]).to(device)
    if a.initial:
        model.load_state_dict(torch.load(a.initial, map_location=device, weights_only=True))
    if a.phase == "test":
        if not a.initial or not (a.out/"frozen_threshold.json").exists():
            raise ValueError("Freeze the validation threshold before reading test tensors")
        x = torch.from_numpy(np.load(a.archive/"tensors/test_x.npy")).to(device)
        np.save(a.out/"test_scores.npy", predict(model, x, True, cfg["batch_size"]))
        return
    a.out.mkdir(parents=True, exist_ok=False)
    if a.phase == "public":
        parts = json.loads((a.source/"prep.json").read_bytes())
        if parts["status"] != "COMPLETE":
            raise ValueError("Require completed GEOID data preparation")
        positive_weight = min(4, max(1, (parts["negative_pixels"]/parts["positive_pixels"])**.5))
        epochs = 2
    else:
        positive_weight = frozen["pixel_positive_weight"]
        epochs = cfg["epochs"]
    history = fit(model, a.source, cfg, device, epochs, positive_weight)
    torch.save(model.state_dict(), a.out/"checkpoint.pt")
    if a.phase != "public":
        x = torch.from_numpy(np.load(a.archive/"tensors/val_x.npy")).to(device)
        np.save(a.out/"val_scores.npy", predict(model, x, True, cfg["batch_size"]))
    (a.out/"train.json").write_text(json.dumps(
        dict(status="COMPLETE", phase=a.phase, initial=str(a.initial) if a.initial else None,
             seed=cfg["seed"], epochs=epochs, architecture="P1", positive_weight=positive_weight,
             device=str(device), loss_history=history), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("control", "public", "finetune", "test"))
    for key in ("archive", "source", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--initial", type=Path)
    args = parser.parse_args()
    main(args)
