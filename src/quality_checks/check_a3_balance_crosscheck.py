"""Compare the open-water calculation and frozen P1 on identical supported pixels."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import numpy as np
import rasterio

from vector_raster_categories import category_paths, draw_category_paths


def run(balance, gf, air, out):
    with rasterio.open(balance) as src:
        transform, crs, dimensions = src.transform, src.crs, src.shape
        bounds = tuple(v/1000 for v in src.bounds)
        read = lambda name: src.read(src.descriptions.index(name)+1)
        scope = read("central_consensus_valid")==1
        before = read("central_consensus_w0")==1
        after = read("central_consensus_w1")==1
        late_scope = read("central_july16_s1d_valid")==1
        late_before = read("central_july16_s1d_w0")==1
        late_after = read("central_july16_s1d_w1")==1
    names = ("p1_quantiles_0.30","p1_log_linear_0.30","p1_quantiles_0.50","p1_log_linear_0.50")
    amounts = lambda m: float(m.sum())*abs(transform.a*transform.e)/1e6
    radar_new = scope & after & ~before
    report = {}
    for scene in names:
        raw = []
        for p in (gf,air):
            with rasterio.open(p) as src:
                if (src.transform,src.crs,src.shape)!=(transform,crs,dimensions):
                    raise ValueError(f"Inconsistent grid {p}")
                raw.append(src.read(src.descriptions.index(scene)+1))
        valid = scope & (raw[0]!=255) & (raw[1]!=255)
        p,q = (valid & (band==1) for band in raw)
        intersection = p & q
        model_vs_proxy_union = valid & (intersection | radar_new)
        report[scene] = {"common_km2":amounts(valid),"gf3b_p1_new_km2":amounts(p),
                         "airsat_p1_new_km2":amounts(q),"p1_intersection_km2":amounts(intersection),
                         "p1_gf3b_new_fraction":float(p.sum()/valid.sum()),
                         "p1_airsat_new_fraction":float(q.sum()/valid.sum()),
                         "p1_both_new_on_s1d_prewater_km2":amounts(intersection & before),
                         "sar_consensus_new_km2":amounts(valid & radar_new),
                         "p1_intersection_vs_sar_consensus_iou":
                             float((intersection & radar_new).sum()/model_vs_proxy_union.sum()) if model_vs_proxy_union.any() else None}
        if scene == names[0]:
            overlays = {"valid":valid,"gf3b_p1_excluding_july4_water":p & ~before,
                        "airsat_p1_excluding_july4_water":q & ~before,
                        "both_p1_excluding_july4_water":intersection & ~before}
            report[scene]["both_p1_excluding_july4_water_km2"] = amounts(overlays["both_p1_excluding_july4_water"])
            p1_state = np.where(valid,1,0)
            p1_state[p & ~q] = 2
            p1_state[q & ~p] = 3
            p1_state[p & q] = 4
    mask_state = lambda valid,w0,w1: np.select([~valid,w0&w1,w1,w0],[0,2,3,4],default=1)
    out.mkdir(exist_ok=True,parents=True)
    with rasterio.open(out/"p1_crosscheck_masks.tif","w",driver="GTiff",
                       crs=crs,transform=transform,height=dimensions[0],width=dimensions[1],
                       count=len(overlays),dtype="uint8",nodata=255,compress="deflate") as dst:
        dst.write(np.stack([np.where(overlays["valid"], value, 255) for value in overlays.values()]).astype("uint8"))
        dst.descriptions = tuple(overlays)
    (out/"p1_crosscheck.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    water_colors = ["#d6dadf","#fafafa","#146782","#39a773","#c18031"]
    water_labels = ["Unknown / excluded","Neither mask","Persistent water","New water","Receded water"]
    plot_data = [
        (p1_state,"7 July · Frozen P1",["#d6dadf","#fafafa","#c18031","#7971b7","#39a773"],
         ["Unknown / excluded","Neither model positive","GF3B only","AIRSAT only","Both positive"]),
        (mask_state(scope,before,after),"4–7 July · Central SAR",water_colors,water_labels),
        (mask_state(late_scope,late_before,late_after),"4–16 July · Same-orbit S1D",water_colors,water_labels),
    ]
    fig, axes = plt.subplots(1,3,figsize=(14,6.8),constrained_layout=True)
    for ax,(data,title,colors,labels) in zip(axes,plot_data,strict=True):
        ax.imshow(data,extent=(bounds[0],bounds[2],bounds[1],bounds[3]),vmin=0,vmax=4,cmap=ListedColormap(colors),interpolation="none")
        ax.set_title(title,fontsize=14)
        ax.set_xlabel("UTM easting (km)",fontsize=13)
        ax.set_ylabel("UTM northing (km)",fontsize=13)
        ax.tick_params(labelsize=12)
        handles=[Line2D([],[],marker="s",linestyle="",color=color,label=label)
                 for color,label in zip(colors,labels,strict=True)]
        ax.legend(handles=handles,loc="lower left",fontsize=12)
    fig.savefig(out/"a3_water_balance.png",dpi=160)
    for ax, (data, _, colors, _) in zip(axes, plot_data, strict=True):
        extent = (bounds[0],bounds[2],bounds[1],bounds[3])
        ax.images[0].remove()
        draw_category_paths(ax, category_paths(data, extent), colors)
    fig.savefig(out/"a3_water_balance.pdf",metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print(json.dumps(report[names[0]],indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("balance","gf","air","out"):
        p.add_argument(key,type=Path)
    run(**vars(p.parse_args()))
