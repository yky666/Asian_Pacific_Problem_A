"""Freeze on attachment validation and score complete candidate spatial splits."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
import rasterio

from check_matched_missed_area import matched_threshold
from run_landcover_routing import align_atlas
from run_validation_ablation import digest, keyed_csv, measure, metrics, write_csv
from train_research_fusion import source_tile


def units(a, part):
    history = json.loads((a.archive/"run.json").read_bytes())
    if digest(a.split) != history["split_sha256"]:
        raise ValueError("Split differs from the original A2 archive")
    split = keyed_csv(a.split)
    manifest = keyed_csv(a.cache/"manifest.csv") if part=="val" else keyed_csv(a.official)
    ids = sorted(sid for sid,row in split.items() if row["split"]==part)
    expected = 136 if part=="val" else 164
    if len(ids)!=expected:
        raise ValueError("Incomplete official evaluation split")
    return {sid: source_tile(manifest[sid], a.cache if part=="val" else None)[1:] for sid in ids}


def evaluate(a):
    part = "val" if a.mode=="freeze" else a.mode
    refs = units(a,part)
    atlases = sorted(a.atlas.glob("*N27*_Map.tif"))
    if not atlases:
        raise FileNotFoundError("No WorldCover source for permanent-water proxy")
    cut = a.output/"frozen_threshold.json"
    if a.mode=="freeze" and cut.exists():
        raise FileExistsError(cut)
    scores = np.load(a.output/f"{part}_scores.npy",allow_pickle=False)
    if scores.shape != (len(refs),256,256) or not np.all(np.isfinite(scores)):
        raise ValueError("Incomplete prediction array")
    if a.mode=="freeze":
        yv = [y&valid for y,valid,_,_ in refs.values()]
        positives = np.concatenate([p[m] for p,m in zip(scores,yv)])
        areas = np.concatenate([unit[2][m] for unit,m in zip(refs.values(),yv)])
        original = json.loads((a.archive/"frozen_before_candidate_test.json").read_bytes())
        threshold = matched_threshold(positives,areas,original["scores_target"])
        cut.write_text(json.dumps(dict(threshold=threshold, source="136-tile attachment validation, fixed FN area target",
            matched_fn_target_m2=original["scores_target"], checkpoint_sha256=digest(a.output/"checkpoint.pt"))))
    freeze = json.loads(cut.read_bytes())
    if digest(a.output/"checkpoint.pt")!=freeze["checkpoint_sha256"]:
        raise ValueError("Checkpoint differs from validation freeze")
    rows=[]
    with ExitStack() as stack:
        covers=[stack.enter_context(rasterio.open(path)) for path in atlases]
        for (sid,(y,valid,area,profile)),score in zip(refs.items(),scores,strict=True):
            pred = score > freeze["threshold"]
            reference_water = (align_atlas(profile,covers)==80)&valid&~y
            row=measure(sid,part,a.output.name,pred,y,valid,area)
            row["worldcover_water_negative_m2"] = float(area[reference_water].sum())
            row["worldcover_water_fp_m2"] = float(area[reference_water&pred].sum())
            rows.append(row)
    write_csv(a.output/f"{part}_comparison_per_tile.csv",rows)
    water=sum(r["worldcover_water_negative_m2"] for r in rows)
    fp=sum(r["worldcover_water_fp_m2"] for r in rows)
    result={**metrics(rows),"threshold":freeze["threshold"],"tiles":len(rows),
            "worldcover_water_negative_m2":water,"worldcover_water_fp_m2":fp,
            "worldcover_water_fp_fraction":fp/water if water else None,
            "water_source":"WorldCover 2021 class 80 intersected with official Label==0, historical proxy",
            "split_sha256":digest(a.split)}
    (a.output/f"{part}_comparison.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("freeze","test"))
    for key in ("archive","cache","split","official","atlas","output"):
        p.add_argument(key,type=Path)
    evaluate(p.parse_args())
