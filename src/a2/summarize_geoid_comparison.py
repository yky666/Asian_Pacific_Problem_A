"""Join both frozen A2 arms and report paired changes on the same cohorts."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path


def rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        result = list(csv.DictReader(f))
    keyed = {r["sample_id"]:r for r in result}
    if len(keyed) != len(result):
        raise ValueError(f"Duplicate evaluation rows in {path}")
    return keyed


def compare(control, transfer, public, output):
    result={}
    for split,n in (("val",136),("test",164)):
        name=f"{split}_comparison"
        baseline, adapted = [json.loads((p/f"{name}.json").read_bytes()) for p in (control,transfer)]
        a,b = [rows(p/f"{name}_per_tile.csv") for p in (control,transfer)]
        if a.keys()!=b.keys() or len(a)!=n or baseline["split_sha256"]!=adapted["split_sha256"]:
            raise ValueError(f"Mismatched {split} cohorts")
        delta=Counter()
        for sid in a:
            for key in ("label_m2","valid_m2","worldcover_water_negative_m2"):
                if a[sid][key]!=b[sid][key]:
                    raise ValueError(f"Reference differs for {sid}: {key}")
            difference=float(b[sid]["absolute_error_m2"])-float(a[sid]["absolute_error_m2"])
            delta["improved" if difference < -1e-6 else "worsened" if difference > 1e-6 else "equal"]+=1
        result[split]={"control":baseline,"transfer":adapted,"paired_area_error_tiles":dict(delta)}
    result["public_holdout"]=json.loads(public.read_bytes())
    result["hengzhou_used_in_fit_or_selection"]=False
    output.write_text(json.dumps(result,indent=2),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("control","transfer","public","output"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    compare(a.control,a.transfer,a.public,a.output)
