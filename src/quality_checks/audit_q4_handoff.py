"""Replay the delivered Q4 model and audit its grid-ID join to frozen A5."""
import csv
from hashlib import sha256
import json
import re
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
TEAM=ROOT/"runs/q4_team_13_v1"
CASES=("strict","central","broad")
TARGET="utm49_1000_331_2533"


def read(path):
    with path.open(newline="",encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def replay_scenarios(tmp):
    for destination, source_name in (
        ("q4_units_v2_central.csv", "q4_units_v3.csv"),
        ("q4_units_v2_strict.csv", "q4_units_v2_strict.csv"),
        ("q4_units_v2_broad.csv", "q4_units_v2_broad.csv"),
        ("e6_scenarios.csv", "e6_scenarios.csv"),
    ):
        (tmp/destination).write_bytes((TEAM/source_name).read_bytes())
    source = (TEAM/"sc13.py").read_text(encoding="utf8")
    anchor = 'OUT=r"E:\\APMCM\\q4run"'
    raster = r'r"E:\APMCM\team_a3a4\expanded_masks.tif"'
    assert source.count(anchor) == source.count(raster) == 1
    portable = source.replace(anchor, "OUT="+repr(str(tmp))).replace(
        raster, repr(str(ROOT/"runs/a3_hengzhou_expanded_v1/expanded_masks.tif")))
    portable += '\nwith open(os.path.join(OUT, "scenario_scores.json"), "w", encoding="utf-8") as f:\n    json.dump(R, f)\n'
    (tmp/"sc13.py").write_text(portable, encoding="utf8")
    return subprocess.check_output([sys.executable, str(tmp/"sc13.py")]).decode("utf8")


def check():
    provenance=json.loads((TEAM/"source.json").read_text(encoding="utf8"))
    for name,meta in provenance["files"].items():
        assert sha256((TEAM/name).read_bytes()).hexdigest()==meta["sha256"],name
    with TemporaryDirectory() as folder:
        tmp=Path(folder)
        for name in ("q4_model_withE6.csv","e6_scenarios.csv","q4_500_full.csv","e6_500.csv"):
            (tmp/name).write_bytes((TEAM/name).read_bytes())
        source=(TEAM/"model13.py").read_text(encoding="utf8")
        anchor='OUT=r"E:\\APMCM\\q4run"'
        assert source.count(anchor)==1
        (tmp/"model13.py").write_text(source.replace(anchor,"OUT="+repr(str(tmp)))+
                                      '\nprint("dir_top_min="+str(min(do)))\n', encoding="utf8")
        model_log=subprocess.check_output([sys.executable,str(tmp/"model13.py")]).decode("utf8")
        w20=int(re.search(r"Top>=(\d+)",model_log)[1])
        dir_top=int(re.search(r"dir_top_min=(\d+)",model_log)[1])
        scale_source=(TEAM/"m500_13.py").read_text(encoding="utf8")
        assert scale_source.count(anchor)==1
        (tmp/"scale.py").write_text(scale_source.replace(anchor,"OUT="+repr(str(tmp))),encoding="utf8")
        scale_log=subprocess.check_output([sys.executable,str(tmp/"scale.py")]).decode("utf8")
        scale_rho=float(re.search(r"rho.*?= ([0-9.]+)",scale_log)[1])
        scale_top=int(re.search(r"Top-10 .*?(\d+)/10",scale_log)[1])
        assert read(tmp/"q4_model_13.csv")==read(TEAM/"q4_model_13.csv")
        calculated=json.loads((tmp/"model13_stats.json").read_text(encoding="utf8"))
        archived=json.loads((TEAM/"model13_stats.json").read_text(encoding="utf8"))
        for metric in ("rho_vs12","top10_overlap","w20_min","dir_med","dir_min","E6_divisor"):
            np.testing.assert_allclose(calculated[metric],archived[metric],atol=1e-10)
        scene_log=replay_scenarios(tmp)
        replay=json.loads((tmp/"scenarios13.json").read_text(encoding="utf8"))
        delivered=json.loads((TEAM/"scenarios13.json").read_text(encoding="utf8"))
        for case in CASES:
            assert replay[case]["top"]==delivered[case]["top"]
            assert replay[case]["pos"]==delivered[case]["pos"]
            assert abs(replay[case]["rho"]-delivered[case]["rho"])<.003
        crop=read(TEAM/"e6_scenarios.csv")
        q4_ids={r["unit_id"] for r in read(TEAM/"q4_model_13.csv")}
        for case in CASES:
            grade_line=[line for line in scene_log.splitlines() if line.strip().startswith(case)][-1]
            replay[case]["grade_counts"]=[int(v) for v in re.findall(r"(?<=级)\s*(\d+)",grade_line)]
            assert sum(replay[case]["grade_counts"])==replay[case]["pos"]
            replay[case]["crop_km2"]=sum(float(r["E6_"+case]) for r in crop if r["unit_id"] in q4_ids)
        assert calculated["drops"]==archived["drops"]
        for group in archived["weights"]:
            np.testing.assert_allclose(list(calculated["weights"][group].values()),
                                       list(archived["weights"][group].values()),atol=1e-10)
    ranked=read(TEAM/"q4_model_13.csv")
    q4={r["unit_id"]:r for r in ranked}
    assert len(q4)==len(ranked)==174
    a5=read(ROOT/"runs/a4_a5_hengzhou_expanded_v1/a4_grids_1000m.csv")
    q4_cases={k:{r["unit_id"]:r for r in read(TEAM/name)} for k,name in
              zip(CASES,("q4_units_v2_strict.csv","q4_units_v3.csv","q4_units_v2_broad.csv"),strict=True)}
    team_top={r["unit_id"] for r in ranked[:10]}
    result=[]
    for case in CASES:
        a5_case={r["unit_id"]:r for r in a5 if r["scenario"]==case}
        common=set(q4)&a5_case.keys()
        assert len(common)==174
        assert all(abs(float(q4[u]["valid_km2"])-float(a5_case[u]["valid_area_m2"])/1e6)<1e-6 for u in common)
        a5_top={u for u,r in a5_case.items() if r["priority_rank"] and int(r["priority_rank"])<=10}
        newer=q4_cases[case][TARGET]
        older=a5_case[TARGET]
        np.testing.assert_allclose(float(newer["H1"]),float(older["flood_area_m2"])/1e6,atol=1e-6)
        result.append(dict(scenario=case,shared_ids=len(common),eligible_a5=sum(r["eligible"]=="True" for r in a5_case.values()),
                           top10_shared_with_q4_central=len(a5_top&team_top),flood_km2=float(newer["H1"]),
                           target_q4_exposed=float(newer["E1"]),target_a5_exposed=float(older["exposed_population_on_supported_cells_est"]),
                           target_a5_priority=int(older["priority_rank"])))
    rank=next(i for i,r in enumerate(ranked,1) if r["unit_id"]==TARGET)
    assert rank==14 and [r["target_a5_priority"] for r in result]==[6,6,16]
    assert ranked[5]["unit_id"]=="utm49_1000_329_2534"
    values=np.array([float(r["DSI13"]) for r in ranked])
    observed=read(TEAM/"q4_units_v3.csv")
    area=sum(float(x["H1"]) for x in ranked); pop=sum(float(x["E1"]) for x in ranked)
    return dict(target=TARGET,q4_central_rank=rank,q4_central_DSI=float(q4[TARGET]["DSI13"]),
                q4_central_grade=int(q4[TARGET]["G13"]),q4_grades=[sum(int(r["G13"])==g for r in ranked) for g in range(1,5)],
                dsi_breaks=np.percentile(values,[25,50,75]).tolist(),dsi_bounds=[values.min(),values.max()],
                q4_observed=len(observed),q4_eligible=len(ranked),q4_eligible_flood_km2=area,q4_eligible_exposed=pop,
                q4_all_flood_km2=sum(float(x["H1"]) for x in observed),q4_all_exposed=sum(float(x["E1"]) for x in observed),
                scale=dict(rho=scale_rho,top10=scale_top),weight_draws=dict(w20_top_min=w20,dir_top_min=dir_top),scenario_replay=replay,cases=result)


if __name__=="__main__":
    print(json.dumps(check(),indent=2))
