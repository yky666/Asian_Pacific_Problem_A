# -*- coding: utf-8 -*-
"""13 指标：三情景 + 500 m"""
import rasterio, numpy as np, sys, csv, os, json, warnings
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
from scipy.stats import spearmanr
OUT=r"E:\APMCM\q4run"
P2=[0.018482,0.127166,0.484413]
with rasterio.open(r"E:\APMCM\team_a3a4\expanded_masks.tif") as s:
    d=list(s.descriptions); A=s.read(); tr=s.transform; Hh,Ww=s.height,s.width
w0=(A[d.index("central_w0")]==1)
keep=set(r["unit_id"] for r in csv.DictReader(open(os.path.join(OUT,"q4_model_13.csv"),encoding="utf-8-sig")))
E6S={r["unit_id"]:r for r in csv.DictReader(open(os.path.join(OUT,"e6_scenarios.csv"),encoding="utf-8-sig"))}
def land_of(uid):
    FP=100; p=uid.split("_"); xk=int(p[2])*1000; yk=int(p[3])*1000
    r0=int(round((tr.f-(yk+1000))/10.0)); c0=int(round((xk-tr.c)/10.0))
    a=max(r0,0); b=min(r0+FP,Hh); c=max(c0,0); e=min(c0+FP,Ww)
    return max((b-a)*(e-c)*100.0/1e6 - w0[a:b,c:e].sum()*100.0/1e6, 1e-6)
def load(sc):
    f=os.path.join(OUT,"q4_units_v2_central.csv" if sc=="central" else "q4_units_v2_%s.csv"%sc)
    out={}
    for r in csv.DictReader(open(f,encoding="utf-8-sig")):
        u=r["unit_id"]
        if u not in keep: continue
        def num(k):
            try: return float(r[k])
            except: return np.nan
        h1=num("H1"); land=land_of(u); ra=h1/land
        g=0 if h1<=0 else (1 if ra<=P2[0] else 2 if ra<=P2[1] else 3 if ra<=P2[2] else 4)
        out[u]=dict(H1=h1,H2=min(1,h1/land),grade=g,E1=num("E1"),pop=num("pop"),E3=num("E3"),
                    E4=num("E4"),E5=0.0,E6=float(E6S[u]["E6_"+sc]),C1=num("C1"),C2=num("C2"),
                    C4=num("C4"),C5=num("C5"))
    return out
cen=load("central")
c5v=[v["C5"] for v in cen.values() if np.isfinite(v["C5"])]; C5M=float(np.median(c5v))
for v in cen.values():
    if not np.isfinite(v["C5"]): v["C5"]=C5M
E1d=np.percentile([v["E1"] for v in cen.values()],95); E3d=np.percentile([v["E3"] for v in cen.values()],95)
E4d=np.percentile([v["E4"] for v in cen.values()],95); E6d=np.percentile([v["E6"] for v in cen.values()],95)
WH=[0.305,0.297,0.398]; WE=[0.172,0.064,0.207,0.282,0.048,0.226]; WC=[0.244,0.152,0.401,0.204]
def dsi(D):
    out={}
    for u,v in D.items():
        if not np.isfinite(v["C5"]): v["C5"]=C5M
        zH=[min(1,v["H1"]/0.484413),min(1,v["H2"]/0.484413),min(1,v["grade"]/4)]
        zE=[min(1,v["E1"]/max(E1d,1e-6)),min(1,v["E1"]/v["pop"]) if v["pop"]>0 else 0.0,
            min(1,v["E3"]/max(E3d,1e-9)),min(1,v["E4"]/max(E4d,1e-9)),min(1,v["E5"]),min(1,v["E6"]/max(E6d,1e-9))]
        zC=[1-min(1,v["C1"]/60),1-min(1,v["C2"]/30),min(1,v["C4"]),1-min(1,v["C5"]/15)]
        SH=sum(w*x for w,x in zip(WH,zH)); SE=sum(w*x for w,x in zip(WE,zE)); SC=sum(w*x for w,x in zip(WC,zC))
        out[u]=(SH**0.545)*(SE**0.273)*((1-SC)**0.182)
    return out
D={sc:load(sc) for sc in ["strict","central","broad"]}
R={sc:dsi(D[sc]) for sc in D}
base=R["central"]
def top(v,k=10): return set(sorted(v,key=v.get,reverse=True)[:k])
print("E 层除数：E1 %.1f E3 %.5f E4 %.4f E6 %.4f" % (E1d,E3d,E4d,E6d))
print("\n%-8s %7s %8s %8s %8s %10s %10s" % ("情景","DSI>0","中位","最大","Top10","与central ρ","耕地被淹"))
for sc in ["strict","central","broad"]:
    v=R[sc]; a=np.array(list(v.values()))
    e6t=sum(float(E6S[u]["E6_"+sc]) for u in v)
    print("%-8s %7d %8.3f %8.3f %8d %10.4f %10.3f" % (sc,(a>0).sum(),np.median(a),a.max(),
        len(top(v)&top(base)), spearmanr([base[u] for u in base],[v[u] for u in base]).correlation, e6t))
q=np.percentile([x for x in base.values() if x>0],[25,50,75])
print("\n中央断点 %s" % [round(float(x),3) for x in q])
for sc in ["strict","central","broad"]:
    a=np.array(list(R[sc].values()))
    c=[((a>0)&(a<=q[0])).sum(),((a>q[0])&(a<=q[1])).sum(),((a>q[1])&(a<=q[2])).sum(),(a>q[2]).sum()]
    print("  %-8s 一级%3d 二级%3d 三级%3d 四级%3d" % (sc,c[0],c[1],c[2],c[3]))
json.dump({sc:{"pos":int((np.array(list(R[sc].values()))>0).sum()),
               "med":float(np.median(list(R[sc].values()))),
               "mx":float(max(R[sc].values())),
               "top":int(len(top(R[sc])&top(base))),
               "rho":float(round(spearmanr([base[u] for u in base],[R[sc][u] for u in base]).correlation,4))}
           for sc in R}, open(os.path.join(OUT,"scenarios13.json"),"w",encoding="utf-8"),ensure_ascii=False,indent=1)
print("\n写出 scenarios13.json")
