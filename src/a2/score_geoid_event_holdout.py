"""Evaluate both frozen checkpoints on the public event-disjoint GEOID holdout."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from research_torch import Fusion, predict


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def run(a):
    packed = json.loads((a.packed/"prep.json").read_bytes())
    chips = [a.packed/"chips"/f"{tile}.npz" for tile in packed["used_tiles"]]
    if (packed["status"] != "COMPLETE" or len(set(chips)) != packed["usable_tiles"]
            or any(not path.is_file() for path in chips)):
        raise ValueError("Require completed public held-out cohort")
    cfg = json.loads((a.archive/"config.json").read_bytes())
    torch.set_num_threads(2)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a.out.mkdir(parents=True, exist_ok=True)
    nets = {}
    for path in (a.control,a.transfer):
        freeze=json.loads((path/"frozen_threshold.json").read_bytes())
        check=path/"checkpoint.pt"
        if digest(check)!=freeze["checkpoint_sha256"]:
            raise ValueError("Held-out comparison needs frozen attachment decisions")
        model=Fusion(cfg["channels"]).to(device)
        model.load_state_dict(torch.load(check,map_location=device,weights_only=True))
        nets[path.name]=(model,freeze["threshold"])
    rows=[]
    for i,file in enumerate(chips,1):
        with np.load(file,allow_pickle=False) as d:
            x=torch.from_numpy(d["x"]).to(device)
            y,valid,water=(d[k] for k in ("y","valid","permanent"))
        for name,(model,threshold) in nets.items():
            mask=predict(model,x,True,cfg["batch_size"])>threshold
            counts={"tp":int((mask&y&valid).sum()),"fp":int((mask&~y&valid).sum()),
                    "fn":int((~mask&y&valid).sum()),"perm":int((water&valid).sum()),
                    "perm_fp":int((mask&water&valid).sum()),"valid":int(valid.sum())}
            rows.append({"tile":file.stem,"arm":name,**counts,
                         "absolute_error_m2":abs(counts["fp"]-counts["fn"])*100})
        if i%50==0:
            print(f"Independent GEOID holdout {i}/{len(chips)}",flush=True)
    with (a.out/"per_tile.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    output={}
    for name in nets:
        selected=[row for row in rows if row["arm"]==name]
        total={k:sum(row[k] for row in selected) for k in ("tp","fp","fn","perm","perm_fp","valid")}
        output[name]={"tiles":len(selected),**total,
                      "iou":total["tp"]/(total["tp"]+total["fp"]+total["fn"]),
                      "permanent_water_fp_rate":total["perm_fp"]/total["perm"],
                      "permanent_water_fp_m2":total["perm_fp"]*100,
                      "tile_area_mae_m2":sum(row["absolute_error_m2"] for row in selected)/len(selected)}
    (a.out/"summary.json").write_text(json.dumps({"cohort":packed,"fixed_attachment_thresholds":True,
                                                 "arms":output},indent=2))
    print(json.dumps(output),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("archive","control","transfer","packed","out"):
        p.add_argument(key,type=Path)
    run(p.parse_args())
