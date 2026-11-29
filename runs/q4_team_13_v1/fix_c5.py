# -*- coding: utf-8 -*-
"""单独重算 C5 并回填 q4_units_v2.csv"""
import rasterio, numpy as np, sys, csv, os, warnings
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
from rasterio.warp import reproject, Resampling
OUT=r"E:\APMCM\q4run"
with rasterio.open(r"E:\APMCM\team_a3a4\expanded_masks.tif") as s:
    tr=s.transform; Hh,Ww=s.height,s.width
sl=np.full((Hh,Ww),np.nan,dtype="float32")
with rasterio.open(r"E:\APMCM\p4data\terrain\Slope.tif") as s:
    reproject(rasterio.band(s,1), sl, src_transform=s.transform, src_crs=s.crs,
              dst_transform=tr, dst_crs="EPSG:32649", resampling=Resampling.bilinear,
              src_nodata=s.nodata, dst_nodata=np.nan)
print("sl 有效 %d, 范围 %.2f–%.2f" % (np.isfinite(sl).sum(), np.nanmin(sl), np.nanmax(sl)))
rows=list(csv.DictReader(open(OUT+r"\q4_units_v2.csv",encoding="utf-8-sig")))
vals=[]
for r in rows:
    p=r["unit_id"].split("_"); xk=int(p[2]); yk=int(p[3])
    r0=int(round((tr.f-(yk+1)*1000.0)/10.0)); c0=int(round((xk*1000.0-tr.c)/10.0))
    a=max(r0,0); b=min(r0+100,Hh); c=max(c0,0); d=min(c0+100,Ww)
    blk=sl[a:b, c:d]
    m=np.isfinite(blk)
    vals.append(round(float(blk[m].mean()),3) if m.any() else "")
print("算出 %d 个，空 %d 个" % (sum(1 for v in vals if v!=""), sum(1 for v in vals if v=="")))
u=np.unique([v for v in vals if v!=""])
print("唯一值 %d 个，范围 %.2f–%.2f，中位 %.2f" % (len(u), min(u), max(u), float(np.median(u))))
for r,v in zip(rows,vals): r["C5"]=v
with open(OUT+r"\q4_units_v2.csv","w",newline="",encoding="utf-8-sig") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("已回填")
