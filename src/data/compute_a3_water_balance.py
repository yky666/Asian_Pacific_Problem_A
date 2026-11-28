"""Measure common-support water changes from calibrated S1D and event SAR scenarios."""

import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from scipy.ndimage import binary_erosion, median_filter


def warp(path, profile, index=1, nearest=False, src_nodata=0):
    settings = {k:profile[k] for k in ("crs","transform","height","width")}
    method = Resampling.nearest if nearest else Resampling.bilinear
    with rasterio.open(path) as src, WarpedVRT(src, **settings, src_nodata=src_nodata,
                         nodata=np.nan, dtype="float32", resampling=method) as ds:
        return ds.read(index)


def inspect_snap_bands(path):
    root = ET.parse(path).getroot()
    seq = [node.text.strip() for node in root.findall(".//Spectral_Band_Info/BAND_NAME")]
    if len(seq) < 4:
        raise ValueError(f"SNAP named band manifest unavailable: {seq}")
    for prefix in ("Sigma0_VV", "Sigma0_VH", "localIncidenceAngle", "layoverShadowMask"):
        if sum(name.lower().startswith(prefix.lower()) for name in seq) != 1:
            raise ValueError(f"Cannot uniquely resolve {prefix} in {seq}")
    return seq


def radar(path, profile, seq):
    vv, vh, angle, shadow = (warp(path,profile,next(i for i,n in enumerate(seq,1)
                                  if n.lower().startswith(name.lower())),nearest=nearest,
                                  src_nodata=src_missing)
        for name,nearest,src_missing in (("Sigma0_VV",False,0),("Sigma0_VH",False,0),
            ("localIncidenceAngle",True,0),("layoverShadowMask",True,None)))
    # A nonpositive band may include genuine below-noise returns. Retain only fully
    # supported samples and count the remainder as unknown.
    valid = np.isfinite(vv) & np.isfinite(vh) & (vv > 0) & (vh > 0) & (angle > 0) & (shadow == 0)
    filtered = [median_filter(np.where(v>0,10*np.log10(np.maximum(v,1e-10)),0),size=3)
                for v in (vv,vh)]
    return filtered, binary_erosion(valid,structure=np.ones((3,3)),border_value=0)


def balance(valid, early, late, area):
    initial, event = valid & early, valid & late
    new, receded = event & ~initial, initial & ~event
    n0,n1,nn,nr,nvalid = map(np.count_nonzero,(initial,event,new,receded,valid))
    if n1-n0 != nn-nr or nvalid == 0:
        raise ValueError("Inconsistent water area accounting")
    return (dict(valid_km2=nvalid*area, initial_water_km2=n0*area, event_water_km2=n1*area,
                 new_km2=nn*area, receded_km2=nr*area, net_km2=(nn-nr)*area,
                 fraction_new=nn/nvalid), (valid,initial,event,new,receded))


def run(grid, air_grid, gfm, snap04, snap16, dem, band_manifest, out):
    with rasterio.open(grid) as ds:
        baseline = ds.read()
        profile = ds.profile.copy()
    with rasterio.open(air_grid) as ds:
        if (ds.transform,ds.crs,ds.shape) != (profile["transform"],profile["crs"],baseline.shape[1:]):
            raise ValueError("AIRSAT is not aligned to the common grid")
        airborne = ds.read(4)
    with rasterio.open(gfm) as ds:
        refwater = ds.read(ds.descriptions.index("july4_observed_water")+1)==1
        gfm_late = ds.read(ds.descriptions.index("july16_observed_water")+1)==1
        gfm_common = ds.read(ds.descriptions.index("gfm_same_orbit_joint")+1)==1
    frame, optical = baseline[6]==1, baseline[7]==1
    gf = baseline[3]
    snap_names = inspect_snap_bands(band_manifest)
    first, valid04 = radar(snap04,profile,snap_names)
    last, valid16 = radar(snap16,profile,snap_names)
    elevation = warp(dem,profile,src_nodata=-9999)
    dy,dx = np.gradient(elevation,10,10)
    slope = np.rad2deg(np.arctan(np.hypot(dx,dy)))
    terrain = (slope<=10) & np.isfinite(slope)
    available_gf = np.isfinite(gf) & (gf>0)
    available_air = np.isfinite(airborne) & (airborne>0)
    joint_peak = frame & valid04 & terrain & binary_erosion(available_gf & available_air,
                         structure=np.ones((3,3)),border_value=0)
    joint_late = frame & valid04 & terrain & valid16
    if not joint_peak.any() or not joint_late.any():
        raise ValueError("No common SAR support")
    anchor = binary_erosion(refwater,iterations=3) & joint_peak & (first[0] < -19) & (first[1] < -25)
    if anchor.sum() < 200:
        raise ValueError("Insufficient dark July-4 reference core for the scenario thresholds")
    # The event images are delivered as different Level-2 DN encodings. An
    # within-scene rank threshold avoids equating their DN or dB scales.
    event_data = {"gf3b":median_filter(np.log1p(np.maximum(np.nan_to_num(gf),0)),size=3),
                  "airsat":median_filter(np.log1p(np.maximum(np.nan_to_num(airborne),0)),size=3)}
    affine = profile["transform"]
    area = abs(affine.a*affine.e-affine.b*affine.d)/1e6
    km2 = lambda m: float(m.sum()*area)
    bands = {}
    scenarios = {}
    gfm_overlap = {}
    for name,q,vv_cut,vh_cut in (("strict",.50,-19,-26), ("central",.65,-17,-24),
                                  ("broad",.80,-15,-22)):
        early = (first[0]<vv_cut) & (first[1]<vh_cut)
        late = (last[0]<vv_cut) & (last[1]<vh_cut)
        cutoffs = {name:float(np.quantile(values[anchor],q)) for name,values in event_data.items()}
        event_water = {name:values < cutoffs[name] for name,values in event_data.items()}
        event_water["consensus"] = event_water["gf3b"] & event_water["airsat"]
        phases = {key:(joint_peak,early,mask) for key,mask in event_water.items()}
        phases["july16_s1d"] = joint_late,early,late
        metrics = {}
        for key,(valid,w0,w1) in phases.items():
            metrics[key], layers = balance(valid,w0,w1,area)
            for label,m in zip(("valid","w0","w1","new","receded"),layers,strict=True):
                bands[f"{name}_{key}_{label}"] = np.where(valid,m,255).astype("uint8")
        gfm_scope = gfm_common & joint_late
        pair = {}
        for date,estimate,external in (("july4",early,refwater),("july16",late,gfm_late)):
            union = gfm_scope & (estimate|external)
            pair[date] = {"valid_km2":km2(gfm_scope),"pred_km2":km2(gfm_scope & estimate),
                          "gfm_km2":km2(gfm_scope & external),
                          "agreement_iou":float((gfm_scope & estimate & external).sum()/union.sum()) if union.any() else None}
        gfm_overlap[name] = pair
        scenarios[name] = dict(s1d_vv_db=vv_cut,s1d_vh_db=vh_cut,anchor_quantile=q,
                               event_log_dn_cutoffs=cutoffs,metrics=metrics)
    out.mkdir(exist_ok=False,parents=True)
    with rasterio.open(out/"water_balance_masks.tif","w",**{
            **profile,"count":len(bands),"dtype":"uint8","nodata":255,"compress":"deflate"}) as ds:
        ds.write(np.stack(list(bands.values())))
        ds.descriptions = tuple(bands)
    support = {"roi_km2":km2(frame),"original_optical_model_km2":km2(optical),
               "s1d_july4_valid_km2":km2(frame & valid04),"s1d_july16_valid_km2":km2(frame & valid16),
               "july4_valid_in_original_gap_km2":km2(frame & valid04 & ~optical),
               "joint_peak_km2":km2(joint_peak),"joint_peak_in_original_gap_km2":km2(joint_peak & ~optical),
               "joint_peak_not_covered_km2":km2(frame & ~joint_peak),
               "joint_july4_16_km2":km2(joint_late),"anchor_km2":km2(anchor)}
    sources = {}
    for path in (grid,air_grid,gfm,snap04,snap16,dem,band_manifest):
        with path.open("rb") as f:
            sources[str(path)] = hashlib.file_digest(f,"sha256").hexdigest()
    result=dict(support=support,scenarios=scenarios,gfm_agreement=gfm_overlap,inputs_sha256=sources,
           scenario_scope="Retrospective open-water sensitivity estimate on low-slope common support. Event DN thresholds use a July4 GFM+S1D dark reference core. No independent July7 labels.")
    (out/"report.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({"support":support,"central":scenarios["central"],"central_gfm":gfm_overlap["central"]},indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("grid","air_grid","gfm","snap04","snap16","dem","band_manifest","out"):
        p.add_argument(key,type=Path)
    run(**vars(p.parse_args()))
