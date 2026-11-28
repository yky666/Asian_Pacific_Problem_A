"""Audit whether explicit inundation extent and intensity change A4 grid ranks."""
import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from audit_submission_chain import CASES


def run(root, out):
    a4 = root/"runs/a4_a5_hengzhou_expanded_v1/a4_grids_1000m.csv"
    a2 = root/"runs/a2_ai_research_v1/frozen_before_candidate_test.json"
    cuts = json.loads(a2.read_bytes())["grade_cutoffs_train_only"]
    with a4.open(newline="",encoding="utf8") as f:
        records = list(csv.DictReader(f))
    cols = ("unit_id","scenario","grade","severity_score","priority_score","priority_rank")
    added, summary = [], {}
    for case in CASES:
        inputs = [r for r in records if r["scenario"]==case and r["eligible"]=="True"]
        rows = []
        for r in inputs:
            area = float(r["flood_area_m2"])
            ratio = float(r["flood_ratio"])
            intensity = 1 + int(np.searchsorted(cuts,ratio,side="right")) if area>0 else 0
            extent = min(1,area/300000)
            old = float(r["severity_score"])
            old_priority = float(r["priority_score"])
            # Split one fifth of the score equally between explicit area and the A2 grade proxy.
            enhanced = .80*old + .10*extent + .10*intensity/4
            priority = .80*old_priority + .10*extent + .10*intensity/4
            severity = 1 + int(np.searchsorted([.20,.40,.65],enhanced,side="right"))
            rows.append(dict(**{key:r[key] for key in cols}, new_area_m2=area, observed_flood_fraction=ratio,
                             intensity_proxy=intensity, enhanced_severity=enhanced,
                             enhanced_priority=priority, enhanced_grade=severity))
        order = sorted((r for r in rows if r["enhanced_priority"]>0),
                       key=lambda r:(-r["enhanced_priority"],r["unit_id"]))
        ranking = {r["unit_id"]:i for i,r in enumerate(order,1)}
        baseline_top = {r["unit_id"] for r in rows if r["priority_rank"] and int(r["priority_rank"])<=10}
        new_top = {r["unit_id"] for r in order[:10]}
        for r in rows:
            r["enhanced_rank"]=ranking.get(r["unit_id"])
        added.extend(rows)
        summary[case] = dict(eligible=len(rows),shared_top10=len(baseline_top & new_top),
                             grades_changed=sum(int(r["grade"])!=r["enhanced_grade"] for r in rows),
                             missing_population_units=sum(r["unknown_population_on_flood"]=="True" for r in inputs))
    out.mkdir(parents=True,exist_ok=True)
    with (out/"grid_sensitivity.csv").open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=list(added[0]))
        writer.writeheader()
        writer.writerows(added)
    hashes={}
    for p in (a4,a2):
        with p.open("rb") as f:
            hashes[p.relative_to(root).as_posix()]=file_digest(f,"sha256").hexdigest()
    report=dict(input_sha256=hashes, cutoffs_transferred_from_attachment=cuts,
                weights={"archived_score":.8,"flood_extent":.1,"intensity_proxy":.1},
                extent_cap_m2=300000, tiers_are_sensitivity_only=True, scenarios=summary)
    (out/"summary.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    run(**vars(parser.parse_args()))
