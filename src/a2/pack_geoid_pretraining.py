"""Pack deterministic 256 px training chips from verified GEOID source tiles."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import json
from pathlib import Path
from time import sleep

import joblib
import numpy as np
import rasterio
from rasterio.windows import Window

from water_evidence import water_inputs


SIDE = 256


def init(prior):
    global WATER
    WATER = joblib.load(prior)


def prepare(tile, entries, root, cache, evaluation=False):
    files = {m["layer"]: root/m["file"] for m in entries}
    with (
        rasterio.open(files["label"]) as ls,
        rasterio.open(files["cloudmask"]) as cs,
        rasterio.open(files["validity"]) as vs,
        rasterio.open(files["s2l2a"]) as os,
        rasterio.open(files["s1rtc"]) as ss,
    ):
        group = (ls, cs, vs, os, ss)
        if any((ds.crs, ds.transform, ds.shape)!=(ls.crs, ls.transform, (1024,1024)) for ds in group):
            raise ValueError(f"Grid mismatch {tile}")
        label = ls.read(1)
        labels = set(np.unique(label))
        if labels - {0, 1, 2, 255}:
            raise ValueError(f"Unexpected labels {labels} in {tile}")
        nominal = (label != 255) & (cs.read(1) == 0) & (vs.read(1) == 1)
        reds = [os.descriptions.index(name)+1 for name in ("B04", "B03", "B02")]
        vv = ss.descriptions.index("VV")+1
        candidates = []
        for r in range(0, 1024, SIDE):
            for c in range(0, 1024, SIDE):
                sl = np.s_[r:r+SIDE, c:c+SIDE]
                valid = nominal[sl]
                enough_support = valid.any() if evaluation else valid.mean() >= .1
                if enough_support:
                    candidates.append((int(((label[sl] == 2) & valid).sum() > 0),
                                       int(valid.sum()), r, c))
        completed = []
        for _, _, r, c in sorted(candidates, reverse=True):
            sl = np.s_[r:r+SIDE, c:c+SIDE]
            win = Window(c, r, SIDE, SIDE)
            rgb_dn = os.read(reds, window=win)
            sigma = ss.read(vv, window=win)
            allowed = nominal[sl] & np.all(rgb_dn > 0, axis=0) & np.isfinite(sigma) & (sigma > 0)
            enough_support = allowed.any() if evaluation else allowed.mean() >= .1
            if not enough_support:
                continue
            scales = np.asarray(os.scales)[np.asarray(reds)-1, None, None]
            offsets = np.asarray(os.offsets)[np.asarray(reds)-1, None, None]
            rgb = np.where(allowed, np.clip((rgb_dn*scales+offsets)/.30, 0, 1), 0).astype("float32")
            db = 10*np.log10(np.where(allowed, sigma, 1))
            sar = np.where(allowed, np.clip((db+32)/37, 0, 1), 0).astype("float32")
            water = water_inputs(WATER, rgb*255, allowed)
            features = np.concatenate((rgb, sar[None], water, allowed[None])).astype("float32")
            completed.append(dict(x=features, y=(label[sl]==2), valid=allowed,
                                  permanent=(label[sl]==1), window=np.asarray([r,c])))
            if not evaluation:
                break
    if completed:
        dest = cache/f"{tile}.npz"
        temp = cache/f"{tile}.part"
        with temp.open("wb") as f:
            if evaluation:
                np.savez(f, **{k:np.stack([chip[k] for chip in completed]) for k in completed[0]})
            else:
                item = completed[0]
                np.savez(f, **item, permanent_area_px=np.count_nonzero(item["valid"]&item["permanent"]))
        temp.replace(dest)
        return tile, True
    (cache/f"{tile}.empty").touch()
    return tile, False


def pack(a):
    inventory = json.loads(a.inventory.read_bytes())["files"]
    groups = defaultdict(list)
    for row in inventory:
        groups[row["tile"]].append(row)
    a.out.mkdir(parents=True, exist_ok=True)
    cache = a.out/"chips"
    cache.mkdir(exist_ok=True)
    waiting = {tile for tile in groups
               if not (cache/f"{tile}.npz").exists() and not (cache/f"{tile}.empty").exists()}
    progress = (len(groups)-len(waiting))//100
    with ProcessPoolExecutor(max_workers=a.workers, initializer=init, initargs=(a.prior,)) as pool:
        running = {}
        while waiting or running:
            for tile in sorted(waiting):
                if len(running)>=a.workers*3:
                    break
                if all((p := a.root/m["file"]).is_file() and p.stat().st_size==m["size"] for m in groups[tile]):
                    running[pool.submit(prepare,tile,groups[tile],a.root,cache,a.evaluation)] = tile
                    waiting.remove(tile)
            if running:
                done,_ = wait(running, timeout=10, return_when=FIRST_COMPLETED)
                for result in done:
                    result.result()
                    del running[result]
            elif waiting:
                sleep(15)
            completed=len(groups)-len(waiting)-len(running)
            if completed//100 > progress:
                progress=completed//100
                print(f"Packed or screened {completed}/{len(groups)} tiles", flush=True)
            if a.download_result.exists():
                note=json.loads(a.download_result.read_bytes())
                if note["status"] != "COMPLETE":
                    raise RuntimeError("Downloader failed; resume it and restart packing")
    files = [cache/f"{tile}.npz" for tile in sorted(groups) if (cache/f"{tile}.npz").is_file()]
    excluded = [tile for tile in sorted(groups) if (cache/f"{tile}.empty").is_file()]
    if len(files) + len(excluded) != len(groups):
        raise ValueError("Packed records do not account for the current download manifest")
    if not files:
        raise ValueError("No usable GEOID chips")
    if a.evaluation:
        (a.out/"prep.json").write_text(json.dumps({"status":"COMPLETE","eligible_tiles":len(groups),
            "usable_tiles":len(files),"used_tiles":[p.stem for p in files],"excluded_tiles":excluded},indent=2))
        return
    counts = dict(positive_pixels=0, negative_pixels=0, permanent_pixels=0)
    tensors = {key: np.lib.format.open_memmap(a.out/f"train_{key}.npy", mode="w+",
                                              dtype="float32" if key=="x" else "uint8",
                                              shape=(len(files),8,SIDE,SIDE) if key=="x" else (len(files),SIDE,SIDE))
               for key in ("x","y","valid")}
    windows = []
    for i,file in enumerate(files):
        with np.load(file,allow_pickle=False) as d:
            for key,t in tensors.items():
                t[i]=d[key]
            counts["positive_pixels"]+=int((d["y"]&d["valid"]).sum())
            counts["negative_pixels"]+=int((~d["y"]&d["valid"]).sum())
            counts["permanent_pixels"]+=int(d["permanent_area_px"])
            windows.append({"tile":file.stem,"row_col":d["window"].tolist()})
    for t in tensors.values():
        t.flush()
    (a.out/"prep.json").write_text(json.dumps({"status":"COMPLETE","eligible_tiles":len(groups),
        "used_tiles":len(files),"excluded_tiles":excluded,
        "windows":windows,**counts},indent=2), encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("inventory", "root", "prior", "download_result", "out"):
        p.add_argument(key,type=Path)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--evaluation",action="store_true")
    pack(p.parse_args())
