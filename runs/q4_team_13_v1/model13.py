# -*- coding: utf-8 -*-
"""13 指标主模型 + 敏感性"""
import csv, sys, os, json, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
from scipy.stats import spearmanr
OUT=r"E:\APMCM\q4run"
rows=list(csv.DictReader(open(os.path.join(OUT,"q4_model_withE6.csv"),encoding="utf-8-sig")))
uids=[r["unit_id"] for r in rows]
def num(x,dd=np.nan):
    try: return float(x)
    except: return dd
c5v=[num(r["C5"]) for r in rows]; C5M=float(np.nanmedian(c5v))
E1d=np.percentile([num(r["E1"]) for r in rows],95); E3d=np.percentile([num(r["E3"]) for r in rows],95)
E4d=np.percentile([num(r["E4"]) for r in rows],95)
e6m={r["unit_id"]:float(r["E6_central"]) for r in csv.DictReader(open(os.path.join(OUT,"e6_scenarios.csv"),encoding="utf-8-sig"))}
E6d=np.percentile([e6m[u] for u in uids],95)
Z={}
for r in rows:
    u=r["unit_id"]; c5=num(r["C5"]); c5=C5M if not np.isfinite(c5) else c5
    pop=num(r["pop"],0.0)
    Z[u]={"H1":min(1,num(r["H1"])/0.484413),"H2":min(1,num(r["H2"])/0.484413),"H3":min(1,num(r["GRADE"])/4),
          "E1":min(1,num(r["E1"])/max(E1d,1e-6)),"E2":min(1,num(r["E1"])/pop) if pop>0 else 0.0,
          "E3":min(1,num(r["E3"])/max(E3d,1e-9)),"E4":min(1,num(r["E4"])/max(E4d,1e-9)),
          "E5":min(1,num(r["E5"],0.0)),"E6":min(1,e6m[u]/max(E6d,1e-9)),
          "C1":1-min(1,num(r["C1"])/60),"C2":1-min(1,num(r["C2"],0.0)/30),
          "C4":min(1,num(r["C4"])),"C5":1-min(1,c5/15)}
LAY={"H":["H1","H2","H3"],"E":["E1","E2","E3","E4","E5","E6"],"C":["C1","C2","C4","C5"]}
def critic(keys,Zl=None):
    Zz=Z if Zl is None else Zl
    M=np.array([[Zz[u][k] for k in keys] for u in uids])
    sd=M.std(0,ddof=1); R=np.nan_to_num(np.corrcoef(M,rowvar=False))
    Cj=sd*np.array([(1-R[i]).sum() for i in range(len(keys))]); Cj=np.nan_to_num(Cj)
    w=Cj/Cj.sum() if Cj.sum()>0 else np.ones(len(keys))/len(keys)
    w=np.maximum(w,0.05); return w/w.sum()
W={L:dict(zip(LAY[L],critic(LAY[L]))) for L in LAY}
LW=(0.545,0.273,0.182)
def dsi(lw=LW,Wl=None,Zl=None):
    Ww=W if Wl is None else Wl; Zz=Z if Zl is None else Zl
    a,b,g=lw; out=[]
    for u in uids:
        SH=sum(Ww["H"][k]*Zz[u][k] for k in Ww["H"])
        SE=sum(Ww["E"][k]*Zz[u][k] for k in Ww["E"])
        SC=sum(Ww["C"][k]*Zz[u][k] for k in Ww["C"])
        out.append((SH**a)*(SE**b)*((1-SC)**g))
    return np.array(out)
print("E6 除数（95分位） %.4f km²" % E6d)
print("层内权：")
for L in LAY: print("  %s %s" % (L,{k:round(v,3) for k,v in W[L].items()}))
d=dsi(); q=np.percentile(d[d>0],[25,50,75])
g=np.array([0 if x==0 else (1 if x<=q[0] else 2 if x<=q[1] else 3 if x<=q[2] else 4) for x in d])
print("\nDSI: min %.4f max %.4f 中位 %.4f  >0 %d/%d" % (d.min(),d.max(),np.median(d),(d>0).sum(),len(d)))
print("断点 %s  分布 %s" % ([round(float(x),3) for x in q],[int((g==k).sum()) for k in [0,1,2,3,4]]))
print("\nTop-10:")
for i in np.argsort(-d)[:10]:
    print("  %-22s DSI=%.3f 面积%.3f 人口%.0f" % (rows[i]["unit_id"].replace("utm49_1000_",""),d[i],float(rows[i]["H1"]),float(rows[i]["E1"])))
base_old=np.array([num(r["DSI_m"]) for r in rows])
print("\n与 12 指标基线：rho %.4f" % spearmanr(base_old,d).correlation)
def top(v,k=10): return set(np.argsort(-v)[:k].tolist())
print("Top-10 重合 %d/10" % len(top(d)&top(base_old)))
# 敏感性
rng=np.random.default_rng(42)
rs=[];ov=[]
for i in range(3):
    for f in [0.8,1.2]:
        v=list(LW); v[i]*=f; dd=dsi(tuple(v)); rs.append(spearmanr(d,dd).correlation); ov.append(len(top(dd)&top(d)))
dr=[];do=[]
for _ in range(50):
    w=rng.dirichlet([8,5,3]); dd=dsi(tuple(w)); dr.append(spearmanr(d,dd).correlation); do.append(len(top(dd)&top(d)))
drops={}
for k in ["H1","H2","H3","E1","E2","E3","E4","E5","E6","C1","C2","C4","C5"]:
    L2={L:[x for x in LAY[L] if x!=k] for L in LAY}
    Wd={L:dict(zip(L2[L],critic(L2[L]))) for L in L2}
    dd=dsi(Wl=Wd); drops[k]=float(round(spearmanr(d,dd).correlation,4))
print("\n敏感性：层权±20%% rho>=%.4f Top>=%d | Dirichlet 中位 %.4f 最小 %.4f" % (min(rs),min(ov),np.median(dr),min(dr)))
print("删一法：", sorted(drops.items(),key=lambda x:x[1])[:5])
h1=np.array([num(r["H1"]) for r in rows])
print("增值：rho(DSI,H1)=%.3f Top10=%d" % (spearmanr(d,h1).correlation,len(top(d)&top(h1))))
for r,v,gg in zip(rows,d,g): r["DSI13"]=round(float(v),5); r["G13"]=int(gg)
out=sorted(rows,key=lambda r:-float(r["DSI13"]))
with open(os.path.join(OUT,"q4_model_13.csv"),"w",newline="",encoding="utf-8-sig") as f:
    w=csv.DictWriter(f,fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
json.dump({"E6_divisor":float(E6d),"weights":{L:{k:float(v) for k,v in W[L].items()} for L in W},
           "rho_vs12":float(round(spearmanr(base_old,d).correlation,4)),"top10_overlap":len(top(d)&top(base_old)),
           "w20_min":float(min(rs)),"dir_med":float(np.median(dr)),"dir_min":float(min(dr)),"drops":drops},
          open(os.path.join(OUT,"model13_stats.json"),"w",encoding="utf-8"),ensure_ascii=False,indent=1)
print("\n写出 q4_model_13.csv 与 model13_stats.json")
