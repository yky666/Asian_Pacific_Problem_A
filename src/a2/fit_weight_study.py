"""Fit paired A2 weight controls using only frozen training/validation tensors."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from research_torch import worker


def main(base, study, source, source_run, split, output):
    base_cfg = json.loads(base.read_bytes())
    design = json.loads(study.read_bytes())
    with split.open(newline="", encoding="utf-8-sig") as stream:
        counts = {name: 0 for name in ("train", "val", "test", "excluded")}
        for row in csv.DictReader(stream):
            counts[row["split"]] += 1
    archived = json.loads(source_run.read_bytes())
    if hashlib.sha256(split.read_bytes()).hexdigest() != archived["split_sha256"]:
        raise ValueError("Cached tensor split differs from the requested candidate")
    expected = {"train_x": (counts["train"], 8, 256, 256), "val_x": (counts["val"], 8, 256, 256)}
    expected.update({f"train_{role}": (counts["train"], 256, 256) for role in ("y", "valid", "area")})
    if not torch.cuda.is_available():
        raise RuntimeError("Expected a CUDA device for the paired experiment")
    output.mkdir(parents=True, exist_ok=False)
    tensors = output / "train_val_tensors"
    tensors.mkdir()
    paths = {}
    for key, shape in expected.items():
        path = (source / f"{key}.npy").resolve(strict=True)
        if np.load(path, mmap_mode="r", allow_pickle=False).shape != shape:
            raise ValueError(f"Unexpected tensor shape for {key}")
        link = tensors / path.name
        link.symlink_to(path)
        sha = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                sha.update(chunk)
        paths[key] = {"path": str(path), "sha256": sha.hexdigest()}
    meta = {"tensor_sources": paths, "split_sha256": archived["split_sha256"],
            "base_config_sha256": hashlib.sha256(base.read_bytes()).hexdigest(),
            "study_design_sha256": hashlib.sha256(study.read_bytes()).hexdigest(),
            "worker_sha256": hashlib.sha256(Path(__file__).with_name("research_torch.py").read_bytes()).hexdigest(),
            "split_counts": counts, "training_seeds": design["seeds"], "test_read": False}
    (output / "inputs.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    for seed in design["seeds"]:
        target = output / f"seed_{seed}"
        target.mkdir()
        config = {**base_cfg, **design, "seed": seed}
        (target / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        print(f"Paired validation experiment, seed {seed}", flush=True)
        worker("fit", tensors, target, config)
    (output / "fit_complete.json").write_text(json.dumps({"runs": len(design["seeds"]) * len(design["arm_order"]),
                                                         "test_read": False}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "study", "source", "source_run", "split", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    main(args.base, args.study, args.source, args.source_run, args.split, args.output)
