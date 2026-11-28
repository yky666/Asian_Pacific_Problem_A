"""Audit product times, DN distributions, and whether spatial shifts explain disagreement."""

import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import rasterio
from scipy.ndimage import binary_erosion, gaussian_gradient_magnitude
from scipy.integrate import solve_ivp
from scipy.signal import fftconvolve
from scipy.stats import spearmanr


def measure(first, second, stable, common, a, b):
    # Use a fixed interior support for every translation and no wraparound pixels.
    d = 12
    valid = binary_erosion(common, np.ones((2*d+1,2*d+1)))
    bounds = np.s_[d:-d,d:-d]
    valid = valid[bounds]
    ga, ar = a[bounds], b
    ar_count = fftconvolve(ar,valid[::-1,::-1],mode="valid")
    overlaps = fftconvolve(ar,(valid&ga)[::-1,::-1],mode="valid")
    base_count = (valid&ga).sum()
    scores = np.divide(overlaps, base_count+ar_count-overlaps)
    iy,ix = np.unravel_index(np.nanargmax(scores),scores.shape)
    edges = [gaussian_gradient_magnitude(np.log1p(np.nan_to_num(x)),1.4) for x in (first,second)]
    stability = binary_erosion(stable,np.ones((5,5)))
    select = stability & (edges[0]>np.percentile(edges[0][stability],70))
    return dict(interior_support_km2=float(valid.sum()/10000),
                mask_iou_no_shift=float(scores[d,d]),
                best_mask_iou_within_120m_diagnostic_only=float(scores[iy,ix]),
                best_overlap_offset_dy_dx_pixels=[int(iy-d),int(ix-d)],
                land_edges_spearman_no_shift=float(spearmanr(edges[0][select],edges[1][select]).statistic),
                stable_land_dn_percentiles={key:np.percentile(values[stable],[5,25,50,75,95]).tolist()
                                            for key,values in (("gf3b",first),("airsat",second))})


def gf3_ascending_node(xml, clock):
    platform = xml.find("platform")
    xyz = np.array([float(platform.findtext(key)) for key in ("Xs","Ys","Zs")])
    ecef_velocity = np.array([float(platform.findtext(key)) for key in ("Vxs","Vys","Vzs")])
    omega = 7.292115e-5
    inertial_velocity = ecef_velocity + np.cross([0,0,omega],xyz)

    def motion(_t,state):
        pos,vel = state[:3],state[3:]
        return np.r_[vel,-3.986004418e14*pos/(np.linalg.norm(pos)**3)]

    def equator(_t,state):
        return state[2]

    estimate = solve_ivp(motion,(0,-1200),np.r_[xyz,inertial_velocity],
                         events=equator,rtol=1e-9,atol=1e-3,max_step=5)
    seconds, = estimate.t_events[0]
    x,y,_,_,_,vz = estimate.y_events[0][0]
    if vz <= 0:
        raise ValueError("Equator crossing is not ascending")
    longitude = np.rad2deg(np.arctan2(y,x)-omega*seconds)
    utc_like = clock+timedelta(seconds=float(seconds))
    solar = utc_like+timedelta(hours=float(longitude/15))
    return dict(offset_seconds=float(seconds), cross_longitude_deg=float(longitude),
                inferred_solar_time_if_xml_utc=solar.strftime("%H:%M:%S"),
                inferred_solar_time_if_xml_bjt=(solar-timedelta(hours=8)).strftime("%H:%M:%S"),
                nominal_mission_ascending_solar_time="18:00 local mean solar time (WMO descending 06:00)",
                assumption="Two-body propagation using platform state vector and Earth rotation, used only to disambiguate the timestamp.")


def main(a):
    g, x = (ET.parse(path).getroot() for path in (a.gf_xml,a.air_xml))
    times = g.find("imageinfo/imagingTime")
    gf_time = datetime.fromisoformat(g.findtext("platform/CenterTime"))
    air_time = datetime.fromisoformat(x.findtext("platform/CenterTime"))
    fields = {"gf3b":{"start_verbatim":times.findtext("start"),"end_verbatim":times.findtext("end"),
                       "center_verbatim":gf_time.isoformat(),"timezone_explicit":False,
                       "direction":g.findtext("Direction"),"look_side":g.findtext(".//lookDirection"),
                       "look_angle_deg":float(g.findtext(".//centerLookAngle")),"band_used":"HH",
                       "q":float(g.findtext("imageinfo/QualifyValue/HH")),
                       "k":float(g.findtext("processinfo/CalibrationConst/HH"))},
              "airsat":{"center_verbatim":air_time.isoformat(),
                         "published_start_local":"2026-07-07 15:00:37",
                         "direction":x.findtext("Direction"),"look_side":x.findtext("LookSide"),
                         "look_angle_deg":float(x.findtext(".//centerLookAngle")),"band_used":"VV",
                         "q":float(x.findtext("imageinfo/QualifyValue")),
                         "k":float(x.findtext("processinfo/CalibrationConst"))},
              "airsat_minus_gf3b_center_minutes": {"if_gf3b_utc":(air_time-(gf_time+timedelta(hours=8))).total_seconds()/60,
                                                     "if_gf3b_local":(air_time-gf_time).total_seconds()/60}}
    with rasterio.open(a.gf_grid) as first, rasterio.open(a.air_grid) as second:
        if (first.crs,first.transform,first.shape)!=(second.crs,second.transform,second.shape):
            raise ValueError("Unexpectedly heterogeneous comparison grids")
        gf,air = first.read(4), second.read(4)
        scl,common = first.read(6), (first.read(8)==1)&(second.read(8)==1)
    with rasterio.open(a.gf_result) as first, rasterio.open(a.air_result) as second:
        band = first.descriptions.index("p1_quantiles_0.30")+1
        p,q = first.read(band)==1,second.read(band)==1
    fields["gf3b_time_inference"]=gf3_ascending_node(g,gf_time)
    fields["diagnostic"]=measure(gf,air,common & np.isin(scl,(4,5)),common,p,q)
    fields["notes"]="Mask translations are a sensitivity check, not an image registration or an estimate of spatial accuracy. GF3B timezone is inferred from its orbit, not an explicit XML field."
    a.out.write_text(json.dumps(fields,indent=2),encoding="utf-8")
    print(json.dumps(fields,indent=2))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("gf_xml","air_xml","gf_grid","air_grid","gf_result","air_result","out"):
        p.add_argument(key,type=Path)
    main(p.parse_args())
