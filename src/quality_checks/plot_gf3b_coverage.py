"""Measure and draw GF3B scene footprints from their original product XML."""

import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator, FuncFormatter
from rasterio.warp import transform_geom
from shapely.geometry import Polygon, box, mapping, shape


def scene(path):
    raw = path.read_bytes()
    xml = ET.fromstring(raw)
    photo = xml.find("imageinfo")
    corner = photo.find("corner")
    vertices = [(float(corner.findtext(f"{name}/longitude")), float(corner.findtext(f"{name}/latitude")))
                for name in ("topLeft", "topRight", "bottomRight", "bottomLeft")]
    outline = Polygon(vertices)
    if not outline.is_valid or outline.area <= 0:
        raise ValueError(f"Invalid footprint for {path}")
    return {"id": path.name.removesuffix(".meta.xml"), "xml_sha256": hashlib.sha256(raw).hexdigest(),
            "start_xml": photo.findtext("imagingTime/start"), "end_xml": photo.findtext("imagingTime/end"),
            "level": xml.findtext("productinfo/productLevel"), "type": xml.findtext("productinfo/productType"),
            "polarization": xml.findtext("productinfo/productPolar"), "bits": photo.findtext("imagebit"),
            "nominal_resolution_m": xml.findtext("productinfo/NominalResolution"),
            "pixel_spacing_m": [float(photo.findtext(key)) for key in ("widthspace", "heightspace")],
            "footprint": outline}


def area(geom):
    geoms = geom.geoms if hasattr(geom, "geoms") else [geom]
    return sum(shape(transform_geom("EPSG:4326", "EPSG:32649", mapping(g))).area for g in geoms
               if not g.is_empty and g.geom_type == "Polygon") / 1e6


def draw(ax, geom, color, *, line=False, alpha=1, style="-", width=1.4):
    if geom.is_empty:
        return
    if geom.geom_type == "Polygon":
        x, y = geom.exterior.xy
        if line:
            ax.plot(x, y, color=color, linewidth=width, linestyle=style, alpha=alpha)
        else:
            ax.fill(x, y, color=color, alpha=alpha, linewidth=0)
    else:
        for part in geom.geoms:
            draw(ax, part, color, line=line, alpha=alpha, style=style, width=width)


def plot(output, pre, post, joint, county, focus, report):
    for font in (Path("C:/Windows/Fonts/msyh.ttc"), Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")):
        if font.exists():
            font_manager.fontManager.addfont(font)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
            break
    colors = {"pre": "#3C78AC", "post": "#CD703D", "joint": "#306954", "county": "#536474", "focus": "#151A25"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), gridspec_kw={"width_ratios": [1.4, 1]}, facecolor="white")
    fig.subplots_adjust(left=.074, right=.985, top=.81, bottom=.24, wspace=.26)
    fig.suptitle("六蓝水库 GF3B 灾前、灾中影像覆盖", x=.075, y=.975, ha="left", fontsize=20, weight="bold")
    fig.text(.075, .906, "NCDC · 2026 年 6 月 3 日与 7 月 7 日 · 场景四角范围", fontsize=11, color="#475665")
    left, bottom, right, top = focus.bounds
    views = [(*pre.union(post).union(county).bounds, .07, "区域全景", .5),
             (left, bottom, right, top, .038, "六蓝候选检索框", .05)]
    for ax, (x0, y0, x1, y1, pad, title, tick) in zip(axes, views):
        draw(ax, pre, colors["pre"], alpha=.32)
        draw(ax, post, colors["post"], alpha=.31)
        draw(ax, joint, colors["joint"], alpha=.76)
        draw(ax, county, colors["county"], line=True, style="--", alpha=.78)
        draw(ax, focus, colors["focus"], line=True, width=1.8)
        ax.set(xlim=(x0-pad, x1+pad), ylim=(y0-pad, y1+pad), xlabel="经度（°E）", ylabel="纬度（°N）")
        ax.set_aspect(1.09)
        ax.set_title(title, loc="left", fontsize=12, pad=10)
        ax.xaxis.set_major_locator(MultipleLocator(tick))
        ax.yaxis.set_major_locator(MultipleLocator(tick))
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.2f}"))
        ax.grid(alpha=.2)
        ax.tick_params(labelsize=8)
    row = report["targets"]["reservoir_search_box"]
    axes[1].text(.03, .94, f"共同覆盖 {row['joint_fraction']:.1%}", transform=axes[1].transAxes,
                 va="top", fontsize=11, bbox={"facecolor": "white", "edgecolor": "none", "alpha": .94})
    fig.legend(handles=[Patch(color=colors["pre"], alpha=.5, label="6 月 3 日灾前"),
                        Patch(color=colors["post"], alpha=.5, label="7 月 7 日灾中"),
                        Patch(color=colors["joint"], alpha=.8, label="两期交集"),
                        Line2D([0], [0], color=colors["county"], ls="--", label="横县历史边界（2017）"),
                        Line2D([0], [0], color=colors["focus"], label="六蓝候选检索框")],
               loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(.5, .088), fontsize=9)
    fig.text(.075, .051, "来源  NCDC 原始产品 XML 四角点、geoBoundaries 2017 历史边界、项目检索框。",
             fontsize=8, color="#475665")
    fig.text(.075, .025, "边界代表场景空间范围。有效像元、配准和洪水面积另行核验。", fontsize=8, color="#475665")
    fig.savefig(output / "gf3b_scene_coverage.png", dpi=200)
    plt.close(fig)


def audit(meta, output):
    scenes = [scene(path) for path in sorted(meta.glob("*.meta.xml"))]
    pre, = [row for row in scenes if "20260603_L2_" in row["id"]]
    post, = [row for row in scenes if "20260707_L2_" in row["id"]]
    l1, = [row for row in scenes if "20260603_L1A_" in row["id"]]
    pre_outline, post_outline = pre["footprint"], post["footprint"]
    joint = pre_outline.intersection(post_outline)
    config = json.loads(Path("configs/data/hengzhou.json").read_bytes())
    boundary = Path("data/processed/gis/heng_county_2017_geoboundaries_candidate.geojson")
    county = shape(json.loads(boundary.read_bytes())["features"][0]["geometry"])
    targets = {"reservoir_search_box": box(*config["reservoir_search_bbox"]),
               "heng_county_2017": county, "city_search_box": box(*config["city_search_bbox"])}
    measurements = {}
    for key, target in targets.items():
        target_area = area(target)
        values = {key: area(target.intersection(layer))
                  for key, layer in (("pre", pre_outline), ("post", post_outline), ("joint", joint))}
        measurements[key] = {"area_km2": target_area, **{f"{k}_km2": v for k, v in values.items()},
                             **{f"{k}_fraction": min(1.0, v / target_area) for k, v in values.items()}}
    report = {
        "method": "NCDC XML corner polygons intersected in WGS84, areas measured in EPSG:32649",
        "boundary_sha256": hashlib.sha256(boundary.read_bytes()).hexdigest(),
        "scenes": [{**row, "footprint": mapping(row["footprint"])} for row in scenes],
        "pre_l1_l2_same_xml_acquisition": l1["start_xml"] == pre["start_xml"] and l1["end_xml"] == pre["end_xml"],
        "scene_areas_km2": {"pre": area(pre_outline), "post": area(post_outline), "joint": area(joint)},
        "targets": measurements,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "coverage.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    layers = {"pre_l2": pre_outline, "post_l2": post_outline, "joint": joint, **targets}
    features = [{"type": "Feature", "properties": {"layer": k}, "geometry": mapping(g)} for k, g in layers.items()]
    (output / "coverage.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": features}),
                                            encoding="utf-8")
    plot(output, pre_outline, post_outline, joint, county, targets["reservoir_search_box"], report)
    print(json.dumps(measurements, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit(args.metadata, args.output)
