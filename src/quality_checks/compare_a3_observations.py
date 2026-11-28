"""Compare frozen outputs and observed support without treating a prediction as a label."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import rasterio
from scipy.ndimage import gaussian_gradient_magnitude


def read(path, profile=None):
    with rasterio.open(path) as src:
        if profile and any(src.profile[k] != profile[k] for k in ("crs", "transform", "width", "height")):
            raise ValueError(f"Unaligned raster {path}")
        return dict(zip(src.descriptions, src.read(), strict=True)), src.profile.copy()


def check_alignment(first, second, stable):
    """Check clear-land edge offsets on the shared grid without applying a shift."""
    edges = [gaussian_gradient_magnitude(np.log1p(np.nan_to_num(scene)), 1.4)
             for scene in (first, second)]
    offsets = []
    height, width = stable.shape
    for row in range(5, height-100, 96):
        for col in range(5, width-100, 96):
            mask = stable[row:row+96,col:col+96]
            if mask.mean() < .85:
                continue
            reference = edges[0][row:row+96,col:col+96][mask]
            if reference.std() == 0:
                continue
            scores = []
            for dy in range(-4,5):
                for dx in range(-4,5):
                    candidate = edges[1][row+dy:row+dy+96,col+dx:col+dx+96][mask]
                    if candidate.std() > 0:
                        scores.append((float(np.corrcoef(reference,candidate)[0,1]),dy,dx))
            if scores:
                offsets.append(max(scores))
    accepted = [(r,dy,dx) for r,dy,dx in offsets if r >= .18 and abs(dy) < 4 and abs(dx) < 4]
    return {"tested_windows":len(offsets), "accepted_windows":len(accepted),
            "accepted_median_peak_correlation":float(np.median([r for r,_,_ in accepted])) if accepted else None,
            "accepted_median_dy_dx_10m_pixels":np.median([v[1:] for v in accepted],axis=0).tolist() if accepted else None,
            "screen_only_no_shift_applied":True}


def main(a):
    gf, profile = read(a.gf/"new_flood_mask.tif")
    air, _ = read(a.air/"new_flood_mask.tif", profile)
    aux, _ = read(a.support/"comparison_support.tif", profile)
    grid, _ = read(a.support/"input_grid.tif", profile)
    source_grid, _ = read(a.gf_grid, profile)
    t = profile["transform"]
    pixel_area = abs(t.a * t.e - t.b * t.d)
    amount = lambda mask: float(np.count_nonzero(mask) * pixel_area / 1_000_000)
    aoi = grid["aoi"] == 1
    prewater = aux["july4_observed_water"] == 1
    shared = (aux["airs_optical_joint"] == 1) & (next(iter(gf.values())) != 255)
    scenarios = {}
    for case in sorted(k for k in gf if k.startswith("p1")):
        common = (gf[case] != 255) & (air[case] != 255)
        if not np.array_equal(shared, common):
            raise ValueError(f"Unexpected support mismatch for {case}")
        first, second = common & (gf[case] == 1), common & (air[case] == 1)
        union = first | second
        scenarios[case] = dict(gf3b_km2=amount(first), airsat_km2=amount(second),
            agreement_km2=amount(first & second), union_km2=amount(union),
            spatial_agreement_iou=float((first & second).sum()/union.sum()) if union.any() else None,
            gf3b_positive_on_july4_water_km2=amount(first & prewater),
            airsat_positive_on_july4_water_km2=amount(second & prewater))
    variant = "p1_quantiles_0.30"
    overlays = dict(
        common_support=shared,
        gf3b_only=shared & (gf[variant] == 1) & (air[variant] == 0),
        airsat_only=shared & (air[variant] == 1) & (gf[variant] == 0),
        both=shared & (gf[variant] == 1) & (air[variant] == 1),
        optical_gap_with_july4_gfm=aux["old_optical_gap_with_july4_gfm"] == 1,
    )
    a.out.mkdir(exist_ok=True, parents=True)
    with rasterio.open(a.out/"comparison.tif","w",**{**profile,"count":len(overlays),"dtype":"uint8","nodata":255}) as ds:
        ds.write(np.stack([np.where(aoi,m,255) for m in overlays.values()]).astype("uint8"))
        ds.descriptions = tuple(overlays)
    joint_gfm = aux["gfm_same_orbit_joint"] == 1
    latewater = aux["july16_observed_water"] == 1
    view = np.where(shared,1,0)
    for value,key in enumerate(("gf3b_only","airsat_only","both"),start=2):
        view[overlays[key]] = value
    pre = np.where(aoi, 1, 0)
    pre[joint_gfm] = 2
    pre[joint_gfm & prewater] = 3
    pre[joint_gfm & ~prewater & latewater] = 4
    fig, axes = plt.subplots(1,2,figsize=(10,7), constrained_layout=True)
    x0, y0, x1, y1 = rasterio.transform.array_bounds(profile["height"],profile["width"],t)
    for ax, data, title, colors, labels in (
        (axes[0],view,"7 July · Frozen P1 cross-sensor comparison",
         ["#e4e6e8","#f8f8f8","#c67824","#635ab1","#267365"],
         ["Missing common data","Common support","GF3B only","AIRSAT-05 only","Both predict flood"]),
        (axes[1],pre,"4–16 July · S1D-derived GFM water",
         ["white","#e4e6e8","#f8f8f8","#276d8a","#5a8e3e"],
         ["Outside AOI","Excluded or missing","Joint support","Water on 4 July","Water only on 16 July"]),
    ):
        ax.imshow(data,extent=(x0/1000,x1/1000,y0/1000,y1/1000),cmap=ListedColormap(colors),vmin=0,vmax=4)
        ax.set(title=title,xlabel="UTM easting (km)",ylabel="UTM northing (km)")
        ax.legend(handles=[plt.Line2D([0],[0],marker="s",linestyle="",color=c,label=l)
                           for c,l in zip(colors,labels,strict=True)],loc="lower left",fontsize=8)
    fig.savefig(a.out/"july_radar_comparison.png",dpi=170)
    report = dict(common_valid_km2=amount(shared), no_common_valid_km2=amount(aoi & ~shared),
                  scenarios=scenarios,
                  alignment_screen=check_alignment(source_grid["event_hh_dn"],grid["event_airsat_vv_dn"],
                                                   shared & np.isin(grid["pre_scl"],(4,5))),
                  statement="Model-to-model agreement, not label accuracy. GFM derived water is ancillary, not independent flood truth.")
    (a.out/"comparison.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("gf","air","support","gf_grid","out"):
        p.add_argument(key,type=Path)
    main(p.parse_args())
