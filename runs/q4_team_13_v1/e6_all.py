# -*- coding: utf-8 -*-
"""E6 三情景 + 500 m：一次重投影，多次求交"""
import rasterio, numpy as np, sys, csv, os, math, warnings, time
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
from rasterio.warp import reproject, Resampling
OUT=r"E:\APMCM\q4run"
t0=time.time()
with rasterio.open(r"E:\APMCM\team_a3a4\expanded_masks.tif") as s:
    d=list(s.descriptions); A=s.read(); tr=s.transform; Hh,Ww=s.height,s.width
print("波段:", [x for x in d if x])
LC=np.zeros((Hh,Ww),dtype="uint8")
with rasterio.open(r"E:\APMCM\landcover\ESA_WorldCover_10m_2021_v200_N21E108_Map.tif") as src:
    reproject(rasterio.band(src,1),LC,src_transform=src.transform,src_crs=src.crs,
              dst_transform=tr,dst_crs="EPSG:32649",resampling=Resampling.nearest,dst_nodata=0)
crop=(LC==40)
print("重投影完成 %.1fs，耕地全域 %.2f km²" % (time.time()-t0,crop.sum()*1e-4), flush=True)
def band(name):
    return (A[d.index(name)]==1) if name in d else None
SC={"central":band("central_new"),"strict":band("strict_new"),"broad":band("broad_new")}
for k,v in SC.items():
    print("  %-8s 掩膜 %s" % (k, "有" if v is not None else "无"))
def cell_sum(mask,xk,yk,F):
    FP=F//10
    r0=int(round((tr.f-(yk+F))/10.0)); c0=int(round((xk-tr.c)/10.0))
    rs=slice(max(r0,0),min(r0+FP,Hh)); cs=slice(max(c0,0),min(c0+FP,Ww))
    if rs.stop<=rs.start or cs.stop<=cs.start: return 0.0
    return float((crop[rs,cs]&mask[rs,cs]).sum())*100.0/1e6
rows=list(csv.DictReader(open(os.path.join(OUT,"q4_model_withE6.csv"),encoding="utf-8-sig")))
out={}
for r in rows:
    u=r["unit_id"]; p=u.split("_"); xk=int(p[2])*1000; yk=int(p[3])*1000
    out[u]={sc:(cell_sum(SC[sc],xk,yk,1000) if SC[sc] is not None else None) for sc in SC}
with open(os.path.join(OUT,"e6_scenarios.csv"),"w",newline="",encoding="utf-8-sig") as f:
    w=csv.writer(f); w.writerow(["unit_id","E6_central","E6_strict","E6_broad"])
    for u,v in out.items(): w.writerow([u,v["central"],v["strict"],v["broad"]])
for sc in SC:
    if SC[sc] is not None:
        tot=sum(SC[sc].astype(bool)[crop].astype(np.float64).sum() for _ in [0])*100/1e6
        print("  %-8s 全域耕地被淹 %.4f km²" % (sc,tot))
print("三情景 E6 完成 %.1fs" % (time.time()-t0), flush=True)
# 500 m
F=500; FP=F//10
cells=[]
xk=math.floor(tr.c/F)*F
while xk<tr.c+Ww*10:
    yk=math.ceil(tr.f/F)*F-F
    while yk>tr.f-Hh*10:
        r0=int(round((tr.f-(yk+F))/10.0)); c0=int(round((xk-tr.c)/10.0))
        rs=slice(max(r0,0),min(r0+FP,Hh)); cs=slice(max(c0,0),min(c0+FP,Ww))
        if rs.stop>rs.start and cs.stop>cs.start and (A[d.index("central_valid")]==1)[rs,cs].sum()>=0.30*FP*FP:
            cells.append((xk,yk))
        yk-=F
    xk+=F
print("500 m 有效格 %d" % len(cells), flush=True)
with open(os.path.join(OUT,"e6_500.csv"),"w",newline="",encoding="utf-8-sig") as f:
    w=csv.writer(f); w.writerow(["uid","E6"])
    for xk,yk in cells:
        w.writerow(["utm49_500_%d_%d"%(xk//500,yk//500), cell_sum(SC["central"],xk,yk,500)])
print("500 m E6 完成 %.1fs" % (time.time()-t0))
