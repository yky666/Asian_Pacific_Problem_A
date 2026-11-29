# -*- coding: utf-8 -*-
"""500 m with E6 + 与 1 km 13 指标的排序对比"""
import csv, sys, os, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
from scipy.stats import spearmanr
OUT=r"E:\APMCM\q4run"
rows=list(csv.DictReader(open(os.path.join(OUT,"q4_500_full.csv"),encoding="utf-8-sig")))
e6={r["uid"]:float(r["E6"]) for r in csv.DictReader(open(os.path.join(OUT,"e6_500.csv"),encoding="utf-8-sig"))}
uids=[r["uid"] for r in rows if r["uid"] in e6]
rows=[r for r in rows if r["uid"] in e6]
def num(x,dd=np.nan):
    try: return float(x)
    except: return dd
P2=[0.018482,0.127166,0.484413]
c5v=[num(r["C5"]) for r in rows]; C5M=float(np.nanmedian(c5v))
E1d=np.percentile([num(r["E1"]) for r in rows],95); E3d=np.percentile([num(r["E3"]) for r in rows],95)
E4d=np.percentile([num(r["E4"]) for r in rows],95); E6d=np.percentile([e6[r["uid"]] for r in rows],95)
Z={}
for r in rows:
    u=r["uid"]; c5=num(r["C5"]); c5=C5M if not np.isfinite(c5) else c5
    pop=num(r["pop"],0.0); h2=num(r["H2"])
    g=0 if h2<=0 else (1 if h2<=P2[0] else 2 if h2<=P2[1] else 3 if h2<=P2[2] else 4)
    Z[u]={"H1":min(1,num(r["H1"])/0.484413),"H2":min(1,h2/0.484413),"H3":min(1,g/4),
          "E1":min(1,num(r["E1"])/max(E1d,1e-6)),"E2":min(1,num(r["E1"])/pop) if pop>0 else 0.0,
          "E3":min(1,num(r["E3"])/max(E3d,1e-9)),"E4":min(1,num(r["E4"])/max(E4d,1e-9)),
          "E5":0.0,"E6":min(1,e6[u]/max(E6d,1e-9)),
          "C1":1-min(1,num(r["C1"])/60),"C2":1-min(1,num(r["C2"],0.0)/30),
          "C4":min(1,num(r["C4"])),"C5":1-min(1,c5/15)}
LAY={"H":["H1","H2","H3"],"E":["E1","E2","E3","E4","E5","E6"],"C":["C1","C2","C4","C5"]}
def critic(keys):
    M=np.array([[Z[u][k] for k in keys] for u in uids])
    sd=M.std(0,ddof=1); R=np.nan_to_num(np.corrcoef(M,rowvar=False))
    Cj=sd*np.array([(1-R[i]).sum() for i in range(len(keys))]); Cj=np.nan_to_num(Cj)
    w=Cj/Cj.sum() if Cj.sum()>0 else np.ones(len(keys))/len(keys)
    return np.maximum(w,0.05)/np.maximum(w,0.05).sum()
W={L:dict(zip(LAY[L],critic(LAY[L]))) for L in LAY}
d={}
for u in uids:
    SH=sum(W["H"][k]*Z[u][k] for k in LAY["H"]); SE=sum(W["E"][k]*Z[u][k] for k in LAY["E"])
    SC=sum(W["C"][k]*Z[u][k] for k in LAY["C"])
    d[u]=(SH**0.545)*(SE**0.273)*((1-SC)**0.182)
print("500 m: %d 格, DSI 中位 %.3f 最大 %.3f, >0 %d" % (len(d),np.median(list(d.values())),max(d.values()),sum(1 for v in d.values() if v>0)))
print("E 层权重:", {k:round(v,3) for k,v in W["E"].items()})
agg={}
for r in rows:
    u=r["uid"]; p=u.split("_"); xk=int(p[2])*500; yk=int(p[3])*500
    key="utm49_1000_%d_%d"%(xk//1000,yk//1000); a=float(r["area"])
    agg.setdefault(key,[0.0,0.0]); agg[key][0]+=d[u]*a; agg[key][1]+=a
agg={k:v[0]/v[1] for k,v in agg.items()}
m1=list(csv.DictReader(open(os.path.join(OUT,"q4_model_13.csv"),encoding="utf-8-sig")))
d1={r["unit_id"]:float(r["DSI13"]) for r in m1}
common=[u for u in d1 if u in agg]
v1=np.array([d1[u] for u in common]); v5=np.array([agg[u] for u in common])
print("\n共同 1 km 单元 %d" % len(common))
print("rho(1km13, 500m聚合) = %.4f" % spearmanr(v1,v5).correlation)
t1=set(sorted(d1,key=d1.get,reverse=True)[:10]); t5=set(sorted(agg,key=agg.get,reverse=True)[:10])
print("Top-10 重合 %d/10" % len(t1&t5))
print("仅 1km:", sorted(x.replace("utm49_1000_","") for x in t1-t5))
print("仅 500m:", sorted(x.replace("utm49_1000_","") for x in t5-t1))
