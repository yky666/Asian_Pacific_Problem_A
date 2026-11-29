"""Prepare and render the A3 terrain overlay using the existing DSM and HydroRIVERS."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from pyproj import Transformer
import rasterio
from rasterio.transform import from_origin, array_bounds, rowcol
from rasterio.warp import reproject, Resampling
from shapely.geometry import box, shape
from shapely.ops import transform as project_shape

ROOT = Path(__file__).resolve().parents[2]
A3 = ROOT/"runs/a3_hengzhou_expanded_v1"
INPUTS = ROOT/"runs/a3_terrain_display_v1"
RAW = ROOT/"data/raw/a2_environment_v1"
DEM = RAW/"Copernicus_DSM_COG_10_N22_00_E109_00_DEM.tif"
RIVERS = RAW/"HydroRIVERS_v10_as_shp.zip"
RESERVOIR = (109.270656,22.943005)
STEP = 90
VE = 8
PALETTE = ("#ffffff","#d9d8e2","#e8e4cd","#19496e","#40abc8","#e07735")
INK = "#24343e"
RIVER = "#22765f"
CORE = "#703c7a"


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def prepare():
    import shapefile
    INPUTS.mkdir(exist_ok=True)
    report = json.loads((A3/"coverage.json").read_bytes())
    with rasterio.open(A3/"expanded_masks.tif") as grid:
        west,south,east,north = grid.bounds
        crs = grid.crs
    affine = from_origin(west,north,STEP,STEP)
    rows,cols = int(np.ceil((north-south)/STEP)),int(np.ceil((east-west)/STEP))
    dst = np.full((rows,cols),np.nan,dtype="float32")
    with rasterio.open(DEM) as source:
        reproject(rasterio.band(source,1),dst,dst_transform=affine,dst_crs=crs,
                  dst_nodata=np.nan,resampling=Resampling.average)
    with rasterio.open(INPUTS/"terrain_90m.tif","w",driver="GTiff",crs=crs,transform=affine,
                       width=cols,height=rows,count=1,dtype="float32",nodata=np.nan,compress="deflate") as out:
        out.write(dst,1)
        out.update_tags(source=DEM.name,vertical_datum="EGM2008",purpose="visualization only")
    bounds = report["extent_wgs84"]
    project = Transformer.from_crs(4326,crs,always_xy=True)
    streams = []
    with zipfile.ZipFile(RIVERS) as z:
        stem = next(n[:-4] for n in z.namelist() if n.endswith("_as.shp"))
        with z.open(stem+".shp") as shp,z.open(stem+".dbf") as dbf,z.open(stem+".shx") as shx:
            with shapefile.Reader(shp=shp,dbf=dbf,shx=shx) as reader:
                for rec in reader.iterShapeRecords(bbox=bounds,fields=["HYRIV_ID","ORD_STRA"]):
                    if int(rec.record["ORD_STRA"]) < 3:
                        continue
                    geom=shape(rec.shape.__geo_interface__).intersection(box(*bounds))
                    if geom.is_empty:
                        continue
                    projected=project_shape(project.transform,geom)
                    lines=[projected] if projected.geom_type=="LineString" else getattr(projected,"geoms",[])
                    for line in lines:
                        if line.geom_type=="LineString":
                            streams.append(dict(id=int(rec.record["HYRIV_ID"]),order=int(rec.record["ORD_STRA"]),
                                                utm49n=[list(p) for p in line.coords]))
    assert streams
    (INPUTS/"rivers.json").write_text(json.dumps(streams,separators=(",",":"))+"\n",encoding="utf8")
    meta=dict(dem=DEM.name,dem_sha256=digest(DEM),network=RIVERS.name,network_sha256=digest(RIVERS),
              dem_url="https://copernicus-dem-30m.s3.amazonaws.com/readme.html",
              river_url="https://www.hydrosheds.org/products/hydrorivers",
              reservoir_source="https://www.amap.com/place/B0FFGXAIC5",reservoir_lonlat=RESERVOIR,
              display_resolution_m=STEP,vertical_exaggeration=VE,
              terrain_cells=int(np.isfinite(dst).sum()),terrain_missing=int(np.isnan(dst).sum()),
              river_segments=len(streams))
    (INPUTS/"sources.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf8")


def load_masks():
    report = json.loads((A3/"coverage.json").read_bytes())
    with rasterio.open(A3/"expanded_masks.tif") as ds:
        def band(name):
            return ds.read(ds.descriptions.index(name)+1)==1
        frame, core, valid, new, water = [band(n) for n in
            ("domain","core_domain","central_valid","central_new","central_w0")]
        assert np.all(~new|valid) and np.all(~valid|frame)
        km2=lambda mask: np.count_nonzero(mask)*abs(ds.transform.a*ds.transform.e)/1e6
        areas=(km2(new&core),km2(new&~core),km2(frame&~valid))
        np.testing.assert_allclose((areas[1],sum(areas[:2])),[
            report["scenarios"]["central"]["additional"]["new_km2"],
            report["scenarios"]["central"]["extended"]["new_km2"]],atol=1e-8,rtol=0)
        category=np.zeros(ds.shape,dtype="uint8")
        category[frame]=1
        category[valid]=2
        category[water&valid]=3
        category[new&core]=4
        category[new&~core]=5
        return report,category,ds.transform,ds.crs,ds.bounds,areas


def outline(transform, bounds):
    w,s,e,n=bounds
    points=np.vstack([np.column_stack((np.linspace(x,u,100),np.linspace(y,v,100)))
                      for (x,y),(u,v) in zip([(w,s),(e,s),(e,n),(w,n)],[(e,s),(e,n),(w,n),(w,s)],strict=True)])
    return np.column_stack(transform.transform(*points.T))


def plot():
    report,cat,affine,crs,bounds,areas=load_masks()
    project=Transformer.from_crs(4326,crs,always_xy=True)
    wide=outline(project,report["extent_wgs84"])
    core=outline(project,report["core_extent_wgs84"])
    reservoir=np.asarray(project.transform(*RESERVOIR))
    streams=json.loads((INPUTS/"rivers.json").read_bytes())
    with rasterio.open(INPUTS/"terrain_90m.tif") as dem:
        z=dem.read(1)
        coarse=np.zeros(dem.shape,dtype=np.uint8)
        reproject(cat,coarse,src_transform=affine,src_crs=crs,
                  dst_transform=dem.transform,dst_crs=dem.crs,resampling=Resampling.nearest)
        t=dem.transform
    rr,cc=np.indices(z.shape)
    x,y=t*(cc+.5,rr+.5)
    levels=matplotlib.colors.to_rgba_array(PALETTE)
    shade=LightSource(azdeg=295,altdeg=40).hillshade(np.nan_to_num(z,nan=float(np.nanmedian(z))),
                                                  vert_exag=VE,dx=STEP,dy=STEP)
    face=levels[coarse]
    face[:,:,:3]*=(.67+.33*shade[:,:,None])
    z[(coarse==0)]=np.nan
    zlo,zhi=float(np.nanmin(z)),float(np.nanmax(z))

    fig=plt.figure(figsize=(10,4.45))
    ax=fig.add_axes([.006,.14,.64,.77],projection="3d",computed_zorder=False)
    ax.plot_surface(x/1000,y/1000,z,facecolors=face,cstride=1,rstride=1,
                    linewidth=0,shade=False,antialiased=False,zorder=1)
    for points,color,style in ((wide,INK,"-"),(core,CORE,"--")):
        rows,cols=rowcol(t,*points.T)
        safe=(rows>=0)&(rows<z.shape[0])&(cols>=0)&(cols<z.shape[1])
        elev=np.full(len(rows),np.nan)
        elev[safe]=z[rows[safe],cols[safe]]
        ax.plot(points[:,0]/1000,points[:,1]/1000,elev+12,c=color,ls=style,lw=.9,zorder=4)
    for line in streams:
        p=np.asarray(line["utm49n"])
        cells=rowcol(t,*p.T)
        good=(cells[0]>=0)&(cells[0]<z.shape[0])&(cells[1]>=0)&(cells[1]<z.shape[1])
        elev=np.full(len(p),np.nan)
        elev[good]=z[cells[0][good],cells[1][good]]
        ax.plot(*p.T/1000,elev+9,c=RIVER,lw=.65,zorder=3)
    r,c=rowcol(t,*reservoir)
    ax.scatter(*(reservoir/1000),float(z[r,c])+24,c="#f7fbfb",edgecolors="#183d53",
               linewidth=.9,s=23,depthshade=False,zorder=6)
    ax.set(xlim=(bounds.left/1000,bounds.right/1000),ylim=(bounds.bottom/1000,bounds.top/1000),
           zlim=(0,1000),xticks=[315,320,325,330],yticks=[2530,2535,2540,2545],
           zticks=[0,500,1000],xlabel="Easting (km)",ylabel="Northing (km)",zlabel="Elevation (m)")
    assert zhi<1000 and zlo>=0
    ax.set_box_aspect(((bounds.right-bounds.left)/1000,(bounds.top-bounds.bottom)/1000,VE))
    ax.set_proj_type("ortho")
    ax.view_init(elev=37,azim=-77)
    for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
        axis.pane.set_facecolor("#f0f2f3")
        axis.pane.set_edgecolor("#dce2e4")
    ax.tick_params(labelsize=10.5,pad=0)
    ax.xaxis.label.set_size(11); ax.yaxis.label.set_size(11); ax.zaxis.label.set_size(11)

    flat=fig.add_axes([.655,.235,.325,.635])
    extent=np.array([bounds.left,bounds.right,bounds.bottom,bounds.top])/1000
    flat.imshow(cat,extent=extent,cmap=ListedColormap(PALETTE),vmin=0,vmax=5,interpolation="nearest")
    for p,col,style in ((wide,INK,"-"),(core,CORE,"--")):
        flat.plot(*p.T/1000,c=col,ls=style,lw=1)
    for line in streams:
        flat.plot(*(np.asarray(line["utm49n"]).T/1000),color=RIVER,lw=.52)
    edge=np.array(project.transform(np.linspace(report["extent_wgs84"][0],report["extent_wgs84"][2],100),
                                   np.full(100,23.0001388889)))/1000
    flat.plot(*edge,c="#4c4e54",ls=":",lw=.9)
    flat.text(.034,.976,"Elevation unavailable north of line",transform=flat.transAxes,va="top",
              fontsize=9.3,color=INK,bbox=dict(fc="white",ec="none",alpha=.9,pad=1.5))
    flat.scatter(*(reservoir/1000),s=22,fc="white",ec="#183d53",lw=.9,zorder=5)
    flat.annotate("Liulan Reservoir",reservoir/1000,xytext=(-38,24),textcoords="offset points",ha="center",
                  fontsize=11,fontweight="bold",color=INK,arrowprops=dict(arrowstyle="-",lw=.75,color=INK),
                  bbox=dict(fc="white",ec="none",alpha=.88,pad=1.3))
    flat.set(xlim=extent[:2],ylim=extent[2:],xticks=[315,320,325,330],yticks=[2530,2535,2540,2545],
             xlabel="UTM 49N easting (km)")
    flat.xaxis.label.set_size(11)
    flat.tick_params(labelsize=10.5)
    flat.spines[:].set_color("#a1a9ad")
    fig.text(.042,.938,"A   Terrain and inundation",color=INK,fontsize=11,fontweight="bold")
    fig.text(.043,.905,"Copernicus surface elevation  |  8x vertical exaggeration",color=INK,fontsize=8)
    fig.text(.650,.938,"B   Complete plan view",color=INK,fontsize=11,fontweight="bold")
    fig.text(.650,.905,f"{areas[0]:.2f} + {areas[1]:.2f} = {sum(areas[:2]):.2f} km² new inundation",
             color=INK,fontsize=8)
    handles=[Patch(fc=PALETTE[i],label=label) for i,label in ((4,"New flood in core"),
              (5,"New flood outside core"),(3,"Pre-event water"),(1,"Unknown flood status"),(2,"Observed, no new flood"))]
    handles.extend([Line2D([],[],color=RIVER,label="Mapped rivers"),Line2D([],[],color=CORE,ls="--",label="Original box"),
                    Line2D([],[],color=INK,label="Expanded boundary")])
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.01),ncol=4,frameon=False,
               fontsize=10.5,handlelength=1.55,columnspacing=.85)
    fig.savefig(ROOT/"paper/figures/a3_terrain_overlay.png",dpi=300,facecolor="white")
    # Rasterize the shaded terrain mesh alone. Keep the map annotations and legend as vectors.
    ax.collections[0].set_rasterized(True)
    flat.images[0].set_interpolation("none")
    fig.savefig(ROOT/"paper/figures/a3_terrain_overlay.pdf",dpi=600,facecolor="white",
                metadata={"CreationDate": None, "ModDate": None})
    print(f"Inside: {areas[0]:.4f}, added: {areas[1]:.4f}, radar unknown: {areas[2]:.4f} km^2")


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--prepare",action="store_true")
    if args.parse_args().prepare:
        prepare()
    plot()
