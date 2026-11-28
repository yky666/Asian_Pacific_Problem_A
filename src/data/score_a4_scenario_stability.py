"""Compare fixed A4 severity grades and priority ranks across three A3 scenarios."""

import argparse
import csv
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


SCENARIOS = ("strict","central","broad")
SEVERITY = np.array([.50,.30,.20])
PRIORITY = np.array([.40,.45,.15])
BREAKS = np.array([.20,.40,.65])


def exposure(root, scenario, size):
    path=root/f"a4_s1d_{scenario}_consensus_exposure_v1"/f"exposure_{size}m.csv"
    with path.open(newline="",encoding="utf-8-sig") as f:
        result={r["unit_id"]:{k:float(v) if v else None for k,v in r.items() if k!="unit_id"}
                for r in csv.DictReader(f)}
    return result


def rank_scenario(rows):
    for unit,v in rows.items():
        area,valid,wet=(v[key] for key in ("unit_area_m2","valid_area_m2","flood_area_m2"))
        if not 0<=wet<=valid+.001:
            raise ValueError(unit)
        coverage=min(1,valid/area)
        p=v["exposed_population_on_supported_cells_est"]
        road=v["potentially_exposed_road_m"]
        terms=np.clip([wet/max(valid,1)/.30,(p or 0)/100,road/500],0,1)
        wet_population_support=v["population_support_over_flood_m2"]
        unknown_pop=wet>0 and wet_population_support<wet-.01
        severity=float(SEVERITY@terms)
        priority=float(PRIORITY@terms)
        candidate=coverage>=.30 and valid>=100000
        highest_terms=terms.copy()
        if unknown_pop:
            highest_terms[1]=1
        v.update(coverage=coverage,eligible=candidate,flood_ratio=wet/valid if valid else None,
                 severity_score=severity if candidate else None,priority_score=priority if candidate else None,
                 grade=int(np.searchsorted(BREAKS,severity,side="right")+1) if candidate else None,
                 population_gap_on_flood_m2=max(0,wet-wet_population_support),
                 unknown_population_on_flood=unknown_pop,
                 grade_upper_if_unsupported_population_high=int(np.searchsorted(BREAKS,SEVERITY@highest_terms,
                                                 side="right")+1) if candidate else None)
    order=sorted((k for k,v in rows.items() if v["eligible"]),
                 key=lambda k:(-rows[k]["priority_score"],k))
    for j,k in enumerate(order,1):
        rows[k]["priority_rank"]=j
    return order


def run(root,out):
    out.mkdir(exist_ok=True,parents=True)
    totals={}
    for size in (1000,2000):
        cases={s:exposure(root,s,size) for s in SCENARIOS}
        ids=set(cases["strict"])
        if any(x.keys()!=ids for x in cases.values()):
            raise ValueError("Inconsistent A4 grids")
        orders={s:rank_scenario(v) for s,v in cases.items()}
        if any(set(keys)!=set(orders["strict"]) for keys in orders.values()):
            raise ValueError("Eligibility changed although A3 common-support mask is held fixed")
        eligible=set(orders["strict"])
        wet_any={k for k in eligible if any(rows[k]["flood_area_m2"]>0 for rows in cases.values())}
        pair={}
        for a,b in combinations(SCENARIOS,2):
            ra,rb=cases[a],cases[b]
            base=sorted(wet_any)
            rho=spearmanr([ra[k]["priority_score"] for k in base],
                          [rb[k]["priority_score"] for k in base]).statistic if len(base)>1 else np.nan
            pair[f"{a}_{b}"]={"same_grade_scored":sum(ra[k]["grade"]==rb[k]["grade"] for k in eligible),
                              "changed_grade_scored":sum(ra[k]["grade"]!=rb[k]["grade"] for k in eligible),
                              "spearman_among_any_scenario_wet":float(rho) if np.isfinite(rho) else None,
                              "top10_common":len(set(orders[a][:10])&set(orders[b][:10]))}
        stable=[]
        sensitive=[]
        for key in sorted(eligible):
            grades={x[key]["grade"] for x in cases.values()}
            if len(grades)>1:
                sensitive.append(key)
            else:
                stable.append(key)
        output=[]
        for s,v in cases.items():
            for key,row in sorted(v.items()):
                output.append(dict(scenario=s,unit_id=key,**row))
        with (out/f"a4_grids_{size}m.csv").open("w",newline="",encoding="utf-8") as f:
            fields=list(dict.fromkeys(k for row in output for k in row))
            csv.DictWriter(f,fieldnames=fields).writeheader()
            csv.DictWriter(f,fieldnames=fields).writerows(output)
        totals[str(size)]={"total_units":len(ids),"scored_units":len(eligible),
            "ungraded_units":len(ids-eligible),"scored_wet_any":len(wet_any),
            "stable_three_scenario_grade":len(stable),"changed_three_scenario_grade":len(sensitive),
            "grade_sensitive_unit_ids":sensitive,"pairwise":pair,
            "top10_all_three":sorted(set.intersection(*(set(k[:10]) for k in orders.values()))),
            "scenario_grades":{s:{str(n):sum(v[k]["grade"]==n for k in eligible) for n in range(1,5)}
                                for s,v in cases.items()}}
    result={"method":{"normalization":[.30,100,500],"severity_weights":SEVERITY.tolist(),
                      "priority_weights":PRIORITY.tolist(),"grade_intervals":BREAKS.tolist(),
                      "min_valid_fraction":.30,"min_valid_area_m2":100000,
                      "population_unknown":"Supported exposure is used in lower score. Upper grade sets the normalized population term to its cap when flood intersects unsupported population cells.",
                      "facility_status":"Coordinate and operational evidence incomplete, excluded from score and kept in separate register."},
            "scales":totals}
    (out/"a4_stability.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(totals,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","out"):
        p.add_argument(key,type=Path)
    run(**vars(p.parse_args()))
