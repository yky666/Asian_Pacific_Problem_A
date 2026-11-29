# -*- coding: utf-8 -*-
"""C4 2SFCA 避难可达性 -> c4_2sfca.csv"""
import csv, math, sys, os, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
from rasterio.warp import transform as wtf
import rasterio
OUT=r"E:\APMCM\q4run"

fac=list(csv.DictReader(open(r"C:\Users\xby\Documents\deepseek-harness\default-workspace\apmcm\facilities_hengzhou.csv",encoding="utf-8-sig")))
CAP={"应急避难场所":1500,"广场":500,"公园":500,"中学":800}
sh=[]
for r in fac:
    c=CAP.get(r["关键词"],0)
    if r["类别"]=="避难集散" or (r["类别"]=="教育" and r["关键词"]=="中学"):
        if c>0: sh.append((float(r["经度"]),float(r["纬度"]),c))
print("避难设施", len(sh), "容量合计", sum(s[2] for s in sh))

rows=list(csv.DictReader(open(os.path.join(OUT,"c5_slope.csv"),encoding="utf-8-sig")))
print("单元", len(rows))

with rasterio.open(r"E:\APMCM\team_a3a4\expanded_masks.tif") as s:
    tr=s.transform
# 单元中心经纬度
cxy=[]
for r in rows:
    i,j=int(r["ci"]),int(r["cj"])
    x,y=tr*(j*100+50, i*100+50)
    lon,lat=wtf("EPSG:32649","EPSG:4326",[x],[y])
    cxy.append((lon[0],lat[0]))
cxy=np.array(cxy); shp=np.array([[s[0],s[1]] for s in sh]); cap=np.array([s[2] for s in sh],float)

# 需求
units=list(csv.DictReader(open(os.path.join(OUT,"q4_units.csv"),encoding="utf-8-sig")))
pidx={}
x0=312000; y0=2550000
for u in units:
    p=u["unit_id"].split("_"); x=int(p[3]); y=int(p[4])
    pidx[(y0-y, x-x0)] = float(u["central_pop_cell"] or 0)
P=np.array([pidx.get((int(r["ci"]),int(r["cj"])),0.0) for r in rows])
print("需求（人口）合计 %.0f，非零单元 %d" % (P.sum(), (P>0).sum()))

# 距离 km（欧氏）
lat0=np.radians(22.95)
D=np.zeros((len(cxy),len(shp)))
for k,(lo,la) in enumerate(shp):
    D[:,k]=np.hypot((cxy[:,0]-lo)*111.32*np.cos(lat0),(cxy[:,1]-la)*110.57)
T=D/30.0*60.0           # 30 km/h -> 分钟
d0=15.0
F=np.exp(-(T/d0)**2)
F[T>d0*3]=0.0

R=np.zeros(len(shp))
for k in range(len(shp)):
    den=(P*F[:,k]).sum()
    R[k]=cap[k]/den if den>0 else 0.0
A=(F*R[None,:]).sum(axis=1)
A95=np.percentile(A[A>0],95) if (A>0).any() else 1.0
An=np.clip(A/A95,0,1)
print("可达性 min %.4f 中位 %.4f max %.4f；95分位 %.4f" % (A.min(), np.median(A), A.max(), A95))

with open(os.path.join(OUT,"c4_2sfca.csv"),"w",newline="",encoding="utf-8-sig") as f:
    w=csv.writer(f); w.writerow(["ci","cj","sfca_raw","sfca_norm"])
    for r,a,an in zip(rows,A,An): w.writerow([r["ci"],r["cj"],round(float(a),6),round(float(an),6)])
print("写出 c4_2sfca.csv")
