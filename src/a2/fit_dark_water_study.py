"""Train the same A2 arms with archived or newly frozen evidence."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from research_torch import worker


def main(base, design_path, data, output):
    design = json.loads(design_path.read_bytes())
    cfg = {**json.loads(base.read_bytes()), **design}
    prep = json.loads((data / "prepare_complete.json").read_bytes())
    if not torch.cuda.is_available() or prep["candidate_test_read"]:
        raise RuntimeError("Expected prepared validation-only inputs and CUDA")
    for part, count in prep["counts"].items():
        old, new = [np.load(data / f"{evidence}_tensors" / f"{part}_x.npy", mmap_mode="r", allow_pickle=False)
                    for evidence in ("old", "new")]
        if not (old.shape == new.shape == (count, 8, 256, 256)):
            raise ValueError(f"Mismatched old/new inputs for {part}")
        if any(not np.array_equal(a[:4], b[:4]) or not np.array_equal(a[7], b[7])
               for a, b in zip(old, new, strict=True)):
            raise ValueError(f"RGB, SAR or valid support changed outside the prior for {part}")
    output.mkdir(parents=True, exist_ok=False)
    for seed in design["seeds"]:
        config = {**cfg, "seed": seed}
        for evidence in ("old", "new"):
            out = output / f"seed_{seed}" / evidence
            out.mkdir(parents=True)
            (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
            print(f"Seed {seed} / {evidence} prior", flush=True)
            worker("fit", data / f"{evidence}_tensors", out, config)
    fingerprints = {name: hashlib.sha256(path.read_bytes()).hexdigest()
                    for name, path in {"base": base, "design": design_path, "fit": Path(__file__),
                                       "worker": Path(__file__).with_name("research_torch.py"),
                                       "frozen_prior": data / "frozen_prior.json",
                                       "prepared": data / "prepare_complete.json"}.items()}
    (output / "fit_complete.json").write_text(json.dumps({
        "seed_arm_evidence_combinations": len(design["seeds"]) * len(design["arm_order"]) * 2,
        "unchanged_non_prior_channels": True, "candidate_test_read": False, "sha256": fingerprints,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "design", "data", "output"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    main(args.base, args.design, args.data, args.output)
