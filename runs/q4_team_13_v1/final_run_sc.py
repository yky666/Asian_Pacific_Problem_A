# -*- coding: utf-8 -*-
"""Q4 最终版：统一 UTM 整公里格网，从掩膜起算到底"""
import rasterio, numpy as np, sys, csv, json, math, os, warnings
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
import networkx as nx
from scipy.spatial import cKDTree
from rasterio.warp import transform as wtf, reproject, Resampling
OUT=r"E:\APMCM\q4run"
import sys as _s
SC=_s.argv[1] if len(_s.argv)>1 else "central"

with rasterio.open(r"E:\APMCM\team_a3a4\expanded_masks.tif") as s:
    d=list(s.descriptions); A=s.read(); tr=s.transform; Hh,Ww=s.height,s.width
valid=(A[d.index("central_valid")]==1); new=(A[d.index(SC+"_new")]==1)
pop=np.load(os.path.join(OUT,"pop_grid.npy")); built=np.load(os.path.join(OUT,"built_grid.npy"))
print("掩膜载入", A.shape, flush=True)

# ---- 单元 ----
x0=math.floor(tr.c/1000)*1000; y0=math.ceil(tr.f/1000)*1000
cells=[]
xk=x0
while xk < tr.c+Ww*10:
    yk=y0-1000
    while yk > tr.f-Hh*10:
        r0=int(round((tr.f-(yk+1000))/10)); c0=int(round((xk-tr.c)/10))
        rs=slice(max(r0,0),min(r0+100,Hh)); cs=slice(max(c0,0),min(c0+100,Ww))
        if rs.stop>rs.start and cs.stop>cs.start and valid[rs,cs].any():
            cells.append((xk,yk,rs,cs))
        yk-=1000
    xk+=1000
print("单元 %d 个" % len(cells), flush=True)

rows=[]
for xk,yk,rs,cs in cells:
    n_=new[rs,cs]; v_=valid[rs,cs]
    fl=n_.sum()*1e-4; va=v_.sum()*1e-4
    rows.append(dict(unit_id="utm49_1000_%d_%d"%(xk//1000,yk//1000),
        H1=round(fl,4), valid_km2=round(va,4),
        E1=round(float(pop[rs,cs][n_].sum()) if n_.any() else 0.0,2),
        pop=round(float(pop[rs,cs].sum()),2),
        E3=round(float((built[rs,cs]&n_).sum())*1e-4,6)))
P2=[0.018482,0.127166,0.484413]
for r in rows:
    ra=r["H1"]/r["valid_km2"] if r["valid_km2"]>0 else 0
    r["grade"]=0 if r["H1"]<=0 else (1 if ra<=P2[0] else 2 if ra<=P2[1] else 3 if ra<=P2[2] else 4)
print("淹没 %.3f km²，人口 %.0f" % (sum(r["H1"] for r in rows), sum(r["E1"] for r in rows)), flush=True)

# ---- E4 + 路网 ----
roads=json.load(open(r"C:\Users\xby\Documents\deepseek-harness\default-workspace\apmcm\q4\data\osm_roads_hengzhou.geojson",encoding="utf-8"))
SAMP=[]; META=[]
for f in roads["features"]:
    cs0=f["geometry"]["coordinates"]
    for (lo1,la1),(lo2,la2) in zip(cs0,cs0[1:]):
        L=math.hypot((lo2-lo1)*111.32*math.cos(math.radians((la1+la2)/2)),(la2-la1)*110.57)
        if L<=0: continue
        n=max(1,int(L/0.05)); t=(np.arange(n)+0.5)/n
        SAMP.append(np.column_stack([lo1+(lo2-lo1)*t, la1+(la2-la1)*t])); META.append((L,n))
S=np.vstack(SAMP)
sx,sy=wtf("EPSG:4326","EPSG:32649",list(S[:,0]),list(S[:,1]))
CC,RR=~tr*(np.array(sx),np.array(sy)); RI=np.floor(RR).astype(int); CI=np.floor(CC).astype(int)
OK=(RI>=0)&(RI<Hh)&(CI>=0)&(CI<Ww)
hit=np.zeros(len(S),bool); hit[OK]=new[RI[OK],CI[OK]]
E4={}; k=0
for L,n in META:
    h=hit[k:k+n].sum(); k+=n
    if h:
        mid=S[k-1]; key="utm49_1000_%d_%d"%(int(mid[0] and 0) or 0,0)  # placeholder
        xx,yy=wtf("EPSG:4326","EPSG:32649",[mid[0]],[mid[1]])
        key="utm49_1000_%d_%d"%(int(xx[0]//1000), int(yy[0]//1000))
        E4[key]=E4.get(key,0.0)+L*h/n
for r in rows: r["E4"]=round(E4.get(r["unit_id"],0.0),4)
print("受淹路段 %.2f km" % sum(E4.values()), flush=True)

# ---- 图 ----
SPEED={"motorway":100,"trunk":80,"primary":60,"secondary":50,"tertiary":40,
       "unclassified":30,"residential":25,"service":20,"track":15,"path":5}
G=nx.Graph()
for f in roads["features"]:
    v=SPEED.get(f["properties"].get("highway",""),25)
    cs0=[(round(c[0],6),round(c[1],6)) for c in f["geometry"]["coordinates"]]
    for a,b in zip(cs0,cs0[1:]):
        if a==b: continue
        L=math.hypot((b[0]-a[0])*111.32*math.cos(math.radians((a[1]+b[1])/2)),(b[1]-a[1])*110.57)
        if L<=0: continue
        w=L*60.0/v
        if G.has_edge(a,b):
            if w<G[a][b]["w"]: G[a][b]["w"]=w
        else: G.add_edge(a,b,w=w)
edges=list(G.edges())
mid=np.array([[(u[0]+v[0])/2,(u[1]+v[1])/2] for u,v in edges])
mx,my=wtf("EPSG:4326","EPSG:32649",list(mid[:,0]),list(mid[:,1]))
mc,mr=~tr*(np.array(mx),np.array(my)); mri=np.floor(mr).astype(int); mci=np.floor(mc).astype(int)
mok=(mri>=0)&(mri<Hh)&(mci>=0)&(mci<Ww)
fl_e=np.zeros(len(edges),bool); fl_e[mok]=new[mri[mok],mci[mok]]
print("被淹边 %d" % fl_e.sum(), flush=True)
nodes=list(G.nodes()); tree=cKDTree(np.array(nodes))
med=[r for r in csv.DictReader(open(r"C:\Users\xby\Documents\deepseek-harness\default-workspace\apmcm\facilities_hengzhou.csv",encoding="utf-8-sig"))
     if r["类别"]=="医疗" and ("综合医院" in r["类型"] or "卫生院" in r["类型"])]
hx,hy=wtf("EPSG:4326","EPSG:32649",[float(r["经度"]) for r in med],[float(r["纬度"]) for r in med])
hl,ha=wtf("EPSG:32649","EPSG:4326",list(hx),list(hy))
hosp=list({nodes[int(tree.query([a,b])[1])] for a,b in zip(hl,ha)})
def multi(g,srcs):
    dd={}
    for s0 in srcs:
        for n,v in nx.single_source_dijkstra_path_length(g,s0,weight="w").items():
            if n not in dd or v<dd[n]: dd[n]=v
    return dd
before=multi(G,hosp)
G2=G.copy(); G2.remove_edges_from([edges[i] for i in np.where(fl_e)[0]])
after=multi(G2,hosp)
reach=[n for n in nodes if n in after]; R=np.array(reach); Rt=cKDTree(R)
print("可达 %d" % len(reach), flush=True)

for r in rows:
    p=r["unit_id"].split("_"); X=int(p[2])*1000+500; Y=int(p[3])*1000+500
    lon,lat=wtf("EPSG:32649","EPSG:4326",[X],[Y])
    kk=min(8,len(reach)); dd,ii=Rt.query([lon[0],lat[0]],k=kk)
    best=1e9; acc=0; node=None
    for d_,i_ in zip(np.atleast_1d(dd),np.atleast_1d(ii)):
        n=tuple(R[i_]); a_=d_*110.57/5.0*60.0; t=a_+after[n]
        if t<best: best=t; acc=a_; node=n
    r["C1"]=round(best,2); r["acc"]=round(acc,2)
    r["C2"]=round(best-(acc+before.get(node,0.0)),2) if node else 0.0

# ---- C4 2SFCA ----
CAP={"应急避难场所":1500,"广场":500,"公园":500,"中学":800}
sh=[]
for r0 in csv.DictReader(open(r"C:\Users\xby\Documents\deepseek-harness\default-workspace\apmcm\facilities_hengzhou.csv",encoding="utf-8-sig")):
    c=CAP.get(r0["关键词"],0)
    if c and (r0["类别"]=="避难集散" or (r0["类别"]=="教育" and r0["关键词"]=="中学")):
        sh.append((float(r0["经度"]),float(r0["纬度"]),c))
shx,shy=wtf("EPSG:4326","EPSG:32649",[s0[0] for s0 in sh],[s0[1] for s0 in sh])
shp=np.column_stack([shx,shy]); cap=np.array([s0[2] for s0 in sh],float)
cen=np.array([[int(r["unit_id"].split("_")[2])*1000+500, int(r["unit_id"].split("_")[3])*1000+500] for r in rows])
D=np.sqrt(((cen[:,None,:]-shp[None,:,:])**2).sum(-1))/1000.0; T=D/30.0*60.0
F=np.exp(-(T/15.0)**2); F[T>45]=0
Pv=np.array([r["pop"] for r in rows])
Rr=np.array([cap[k2]/((Pv*F[:,k2]).sum() or 1) for k2 in range(len(shp))])
acc2=(F*Rr[None,:]).sum(1); a95=np.percentile(acc2[acc2>0],95)
for i,r in enumerate(rows): r["C4"]=round(float(min(1,acc2[i]/a95)),4)

# ---- C5 ----
sl=np.full((Hh,Ww),np.nan,dtype="float32")
with rasterio.open(r"E:\APMCM\p4data\terrain\Slope.tif") as s:
    reproject(rasterio.band(s,1), sl, src_transform=s.transform, src_crs=s.crs,
              dst_transform=tr, dst_crs="EPSG:32649", resampling=Resampling.bilinear,
              src_nodata=s.nodata, dst_nodata=np.nan)
for r in rows:
    p=r["unit_id"].split("_"); xk=int(p[2]); yk=int(p[3])
    r0=int(round((tr.f-(yk+1000))/10)); c0=int(round((xk-tr.c)/10))
    blk=sl[max(r0,0):min(r0+100,Hh), max(c0,0):min(c0+100,Ww)]
    r["C5"]=round(float(np.nanmean(blk)),3) if np.isfinite(blk).any() else float(np.nanmean(sl))

with open(os.path.join(OUT,"q4_units_v2_%s.csv"%SC),"w",newline="",encoding="utf-8-sig") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("写出 q4_units_v2.csv，%d 行" % len(rows))
print("C1 中位 %.1f，C2 中位 %.2f，C4 中位 %.3f，C5 中位 %.1f" % (
    np.median([r["C1"] for r in rows]), np.median([r["C2"] for r in rows]),
    np.median([r["C4"] for r in rows]), np.median([r["C5"] for r in rows])))
