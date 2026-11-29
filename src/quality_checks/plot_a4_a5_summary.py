"""Render the A4 exposure map and the A5 dispatch flow from frozen results."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.path import Path as DrawPath
from matplotlib.patches import Patch, PathPatch, Rectangle

from rasterio.features import rasterize
from shapely.geometry import box

from audit_q4_handoff import CASES, TEAM, replay_scenarios
from plot_flood_rescue_overlay import context_roads, project
from vector_raster_categories import category_paths, draw_category_paths


ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
FIGURES = ROOT / "paper/figures"
REGION = RUNS / "a4_a5_hengzhou_expanded_v1"
INK = "#172d3b"
MUTE = "#4e6371"
ROAD = "#788b95"
WET = "#ae582e"
PRIORITY = "#755682"
SEND = "#106d65"
HELD = "#a1adb8"


def csv_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def json_data(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def cell(uid):
    return tuple(map(int, uid.rsplit("_", 2)[1:]))


def q4_top_ten(model_rows):
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        (tmp/"q4_model_13.csv").write_bytes((TEAM/"q4_model_13.csv").read_bytes())
        replay_scenarios(tmp)
        scores = json_data(tmp/"scenario_scores.json")
    expected = json_data(TEAM/"handoff_audit.json")["scenario_replay"]
    assessed = {r["unit_id"] for r in model_rows}
    assert len(assessed) == len(model_rows) == 174
    ranks = {}
    for case in CASES:
        assert scores[case].keys() == assessed
        assert all(np.isfinite(list(scores[case].values())))
        ranks[case] = sorted(scores[case], key=scores[case].get, reverse=True)[:10]
    for case in CASES:
        assert len(set(ranks[case]) & set(ranks["central"])) == expected[case]["top"]
    assert ranks["central"] == [row["unit_id"] for row in model_rows[:10]]
    return ranks


def road_overlap(case):
    folder = REGION / f"a4_s1d_{case}_consensus_exposure_v1"
    wet = []
    for row in json_data(folder/"road_intersections.geojson")["features"]:
        geometry = row["geometry"]
        assert geometry["type"] in ("LineString", "MultiLineString")
        lines = geometry["coordinates"]
        wet.extend(project(line) for line in (lines if geometry["type"] == "MultiLineString" else [lines]))
    length = sum(np.linalg.norm(np.diff(line, axis=0), axis=1).sum() for line in wet) * 1000
    summary = json_data(folder/"summary.json")
    np.testing.assert_allclose(length, summary["roads_potentially_exposed_m"], atol=.01, rtol=0)
    return wet, summary


def exposure_map():
    model_rows = csv_rows(TEAM/"q4_model_13.csv")
    assessed = [r["unit_id"] for r in model_rows]
    ranks = q4_top_ten(model_rows)
    baseline = set(ranks["central"])
    xy = {uid: cell(uid) for uid in assessed}
    bounds = {uid: box(x*1000, y*1000, (x+1)*1000, (y+1)*1000) for uid, (x, y) in xy.items()}
    flagged = np.array([xy[uid] for tops in ranks.values() for uid in tops])
    x0, y0 = flagged.min(axis=0) - .32
    x1, y1 = flagged.max(axis=0) + 1.32
    inset = (x0, x1, y0, y1)

    limits = (1, 25, 50, 100, 200)
    colors = ["#eef7f5", "#d3ebe5", "#abdbcf", "#72c0b0", "#389a91", "#09656d"]
    labels = ("<1", "1–<25", "25–<50", "50–<100", "100–<200", "≥200")
    outside, unknown, low = "#ffffff", "#d9d8e2", "#faf7ef"
    entered_color = "#275c8b"
    cmap = ListedColormap([outside, unknown, low, *colors])
    fig = plt.figure(figsize=(9.2, 6.10), facecolor="white")
    source_names = dict(strict="q4_units_v2_strict.csv", central="q4_units_v3.csv", broad="q4_units_v2_broad.csv")
    backgrounds = []
    with rasterio.open(RUNS/"a3_hengzhou_expanded_v1/expanded_masks.tif") as ds:
        assert ds.crs.to_epsg() == 32649
        domain = ds.read(ds.descriptions.index("domain")+1) == 1
        l, b, r, t = ds.bounds
        ext = (l/1000, r/1000, b/1000, t/1000)
        roads, _ = context_roads(ext)
        for i, case in enumerate(CASES):
            left = .082 + i*.302
            overview = fig.add_axes([left, .493, .27, .406])
            detail = fig.add_axes([left, .251, .27, .227])
            top = ranks[case]
            entered = [uid for uid in top if uid not in baseline]
            exited = [uid for uid in ranks["central"] if uid not in top]
            pop = {r["unit_id"]: float(r["E1"]) for r in csv_rows(TEAM/source_names[case])}
            assert all(np.isfinite(pop[uid]) and pop[uid] >= 0 for uid in assessed)
            if case == "central":
                assert all(float(r["E1"]) == pop[r["unit_id"]] for r in model_rows)
            valid = ds.read(ds.descriptions.index(case+"_valid")+1) == 1
            wet, summary = road_overlap(case)
            np.testing.assert_allclose((valid & domain).sum()*abs(ds.transform.a*ds.transform.e)/1e6,
                                       summary["valid_area_km2"], atol=1e-5, rtol=0)
            data = rasterize(((bounds[uid], 3+int(np.searchsorted(limits, pop[uid], side="right")))
                              for uid in assessed), out_shape=ds.shape, transform=ds.transform, fill=2, dtype="uint8")
            data[~valid] = 1
            data[~domain] = 0
            for ax, view in ((overview, ext), (detail, inset)):
                image = ax.imshow(data, extent=ext, cmap=cmap, vmin=-.5, vmax=8.5, interpolation="none")
                backgrounds.append((ax, image, data, view))
                if ax is detail:
                    ax.set_xticks([])
                ax.add_collection(LineCollection(roads, color=ROAD, lw=.40, alpha=.72, zorder=2))
                ax.add_collection(LineCollection(wet, color="white", lw=1.65, capstyle="round", zorder=3))
                ax.add_collection(LineCollection(wet, color=WET, lw=1.02, capstyle="round", zorder=4))
                for rank, uid in enumerate(top, 1):
                    x, y = xy[uid]
                    edge = entered_color if uid in entered else PRIORITY
                    ax.add_patch(Rectangle((x, y), 1, 1, fill=False, ec=edge, lw=1.10, zorder=5))
                    if ax is detail:
                        ax.text(x+.23, y+.76, str(rank), color="white", fontsize=10, weight="bold",
                                ha="center", va="center", zorder=6,
                                bbox=dict(boxstyle="round,pad=.13", fc=edge, ec="white", lw=.45))
                for uid in exited:
                    ax.add_patch(Rectangle(xy[uid], 1, 1, fill=False, ec=PRIORITY, lw=1.10, ls="--", zorder=5))
                ax.set(xlim=view[:2], ylim=view[2:], aspect="equal")
                ax.tick_params(labelsize=10.4, length=2, colors=MUTE, labelleft=i==0)
                ax.spines[:].set_color("#9baeb4")
            overview.set(xticks=[314, 320, 326, 332], yticks=[2530, 2535, 2540, 2545])
            overview.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False, ec=MUTE, ls=":", lw=.9, zorder=5))
            overview.set_title(case.title(), loc="left", color=INK, weight="bold", fontsize=13, pad=6)
            detail.set(yticks=[2532, 2534, 2536])
            share = len(baseline & set(top))
            status = "Central reference" if case == "central" else f"{share}/10 retained"
            fig.text(left, .237, status, fontsize=11.6, weight="bold", color=INK)
            if case != "central":
                for label, ids, y, color in (("IN", entered, .200, entered_color), ("OUT", exited, .165, PRIORITY)):
                    fig.text(left, y, label, color=color, weight="bold", fontsize=10)
                    fig.text(left+.04, y, ", ".join(uid.split("_", 2)[2] for uid in ids), color=INK, fontsize=10)
            print(f"A4 {case}: {sum(pop[u] for u in assessed):.2f} exposed, "
                  f"{summary['roads_potentially_exposed_m']/1000:.4f} km roads, {share}/10 retained; "
                  f"in={entered}; out={exited}")

    fig.text(.025, .65, "Northing (km)", rotation="vertical", va="center", color=MUTE, fontsize=11)
    fig.text(.025, .36, "Corridor inset", rotation="vertical", va="center", color=MUTE, fontsize=8.5)
    fig.text(.955, .972, "Easting and northing in UTM 49N (km)", ha="right", color=MUTE, fontsize=10.8)
    fig.text(.082, .126, "Estimated exposed residents per grid", color=INK, fontsize=9, weight="bold")
    people = [Patch(fc=color, ec="#859da3", lw=.35, label=label) for color, label in zip(colors, labels, strict=True)]
    fig.legend(handles=people, loc="center left", bbox_to_anchor=(.076, .10), ncol=6, frameon=False,
               fontsize=11, columnspacing=1.0, handlelength=1.25)
    fig.legend(handles=[
        Line2D([], [], color=WET, lw=1.7, label="Potential road exposure"),
        Line2D([], [], color=ROAD, lw=1, label="Mapped roads"),
        Patch(fc=unknown, ec="#9ba8ab", lw=.35, label="Unknown flood status"),
        Patch(fc=low, ec="#9ba8ab", lw=.35, label="Low support"),
    ], loc="center left", bbox_to_anchor=(.075, .060), ncol=4, frameon=False, fontsize=10.4,
        columnspacing=1.0, handlelength=1.4)
    fig.legend(handles=[
        Patch(fc="none", ec=PRIORITY, label="Top ten / reference"),
        Patch(fc="none", ec=entered_color, label="Entered top ten"),
        Patch(fc="none", ec=PRIORITY, ls="--", label="Exited top ten"),
    ], loc="center left", bbox_to_anchor=(.075, .025), ncol=3, frameon=False,
        fontsize=10.4, columnspacing=1.1, handlelength=1.4)
    fig.savefig(FIGURES/"a4_exposure_priority_roads.png", dpi=300, facecolor="white")
    left, right, bottom, top = ext
    for ax, image, data, view in backgrounds:
        minx, maxx, miny, maxy = view
        rows, cols = data.shape
        dx, dy = (right-left)/cols, (top-bottom)/rows
        i0 = max(0, int(np.floor((top-maxy)/dy)))
        i1 = min(rows, int(np.ceil((top-miny)/dy)))
        j0 = max(0, int(np.floor((minx-left)/dx)))
        j1 = min(cols, int(np.ceil((maxx-left)/dx)))
        bounds = (left+j0*dx, left+j1*dx, top-i1*dy, top-i0*dy)
        image.remove()
        draw_category_paths(ax, category_paths(data[i0:i1, j0:j1], bounds), cmap.colors)
    fig.savefig(FIGURES/"a4_exposure_priority_roads.pdf", facecolor="white",
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def ribbon(ax, x0, x1, y0, y1, width, color):
    dx = (x1 - x0) * .48
    vertices = [(x0, y0), (x0+dx, y0), (x1-dx, y1), (x1, y1),
                (x1, y1+width), (x1-dx, y1+width), (x0+dx, y0+width), (x0, y0+width), (x0, y0)]
    codes = [DrawPath.MOVETO, *[DrawPath.CURVE4]*3, DrawPath.LINETO, *[DrawPath.CURVE4]*3, DrawPath.CLOSEPOLY]
    ax.add_patch(PathPatch(DrawPath(vertices, codes), fc=color, ec="white", lw=.6))


def audit_dispatch(rows, ranks, stock, result):
    by_id = {row["unit_id"]: (float(row["supported_demand"]), float(row["delivered"])) for row in rows}
    assert len(by_id) == len(rows)
    top = {uid for uid in by_id if ranks.get(uid, 11) <= 10}
    assert len(top) == 10 and top == {row["unit_id"] for row in rows if row["a4_top10"] == "True"}
    assert all(0 <= sent <= demand + 1e-6 for demand, sent in by_id.values())
    demand = sum(v[0] for v in by_id.values())
    sent = sum(v[1] for v in by_id.values())
    top_demand = sum(by_id[uid][0] for uid in top)
    top_sent = sum(by_id[uid][1] for uid in top)
    np.testing.assert_allclose(
        [demand, sent, demand-sent, top_demand, top_sent],
        [result[key] for key in ("demand", "delivered", "gap", "top10_supported_demand", "top10_delivered")],
        rtol=0, atol=2e-6,
    )
    used = dict(zip(stock, result["used_stock_by_site"], strict=True))
    np.testing.assert_allclose(sum(used.values()), sent, rtol=0, atol=2e-6)
    assert all(0 <= used[site] <= quantity + 1e-6 for site, quantity in stock.items())
    return used


def scenario_panel(ax, case, stock, used, result):
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 1, 1, ec="#d5dfe2", fc="#f9fbfc", lw=.8))
    ax.text(.06, .935, case.title(), color=INK, fontsize=14, fontweight="bold", va="center")
    ax.text(.18, .851, "STOCK", color=MUTE, fontsize=10.2, weight="bold", ha="center")
    ax.text(.94, .851, "DISPATCH", color=MUTE, fontsize=10.2, weight="bold", ha="right")

    x0, x1, scale = .14, .84, .00052
    for site, label, text_y, bottom in (
        ("west_ingress", "West", .783, .621),
        ("southeast_ingress", "Southeast", .595, .468),
    ):
        total = stock[site]
        sent = used[site]
        held = max(0, total - sent)
        ax.text(.06, text_y, f"{label}  ·  {total:d}", color=INK, fontsize=11, va="center", weight="bold")
        ax.add_patch(Rectangle((x0-.02, bottom), .02, total*scale, fc=INK))
        for portion, offset, shift, color in ((sent, 0, -.014, SEND), (held, sent, .010, HELD)):
            if portion > 1e-6:
                start = bottom + offset * scale
                finish = start + shift
                ribbon(ax, x0, x1, start, finish, portion*scale, color)
                ax.add_patch(Rectangle((x1, finish), .022, portion*scale, fc=color))

    ax.hlines([.418, .238], .06, .94, color="#d9e3e6", lw=.75)
    headers = (("Entrance", .06, "left"), ("Sent", .64, "right"), ("Held", .94, "right"))
    for label, x, align in headers:
        ax.text(x, .385, label, fontsize=10.8, color=MUTE, ha=align, va="center", weight="bold")
    for site, label, y in (("west_ingress", "West", .329), ("southeast_ingress", "Southeast", .275)):
        ax.text(.06, y, label, fontsize=11, color=INK, va="center")
        ax.text(.64, y, f"{used[site]:,.2f}", fontsize=11, color=INK, ha="right", va="center")
        ax.text(.94, y, f"{max(0, stock[site]-used[site]):,.2f}", fontsize=11, color=INK, ha="right", va="center")

    ax.text(.06, .175, "To top ten", color=INK, fontsize=10.4, va="center")
    ax.text(.94, .175, f"{result['top10_delivered']:,.2f}", color=SEND, fontsize=12, va="center",
            ha="right", weight="bold")
    ax.text(.94, .129, f"{result['top10_coverage']:.1%} of their demand",
            color=MUTE, fontsize=10.2, ha="right", va="center")
    ax.text(.06, .065, "All-grid gap", color=INK, fontsize=10.4, va="center")
    ax.text(.94, .065, f"{result['gap']:,.2f}", color="#974823", fontsize=12, va="center",
            ha="right", weight="bold")


def dispatch_flow():
    run = RUNS / "a5_expanded_plans_v1"
    plan = next(row for row in json_data(run / "report.json")["plans"]
                if (row["plan"], row["network"]) == ("current", "wet_closure"))
    stock = plan["stock"]
    assert stock == {"west_ingress": 284, "southeast_ingress": 216, "north_ingress": 0}
    deliveries = csv_rows(run / "dispatch_by_grid.csv")
    priorities = csv_rows(REGION / "a4_grids_1000m.csv")
    fig = plt.figure(figsize=(9.2, 4.15), facecolor="white")
    for i, case in enumerate(("strict", "central", "broad")):
        result = plan["scenarios"][case]
        rows = [row for row in deliveries
                if (row["plan"], row["network"], row["scenario"]) == ("current", "wet_closure", case)]
        ranks = {row["unit_id"]: int(row["priority_rank"]) for row in priorities
                 if row["scenario"] == case and row["priority_rank"]}
        used = audit_dispatch(rows, ranks, stock, result)
        ax = fig.add_axes([.015 + .329*i, .115, .312, .84])
        scenario_panel(ax, case, stock, used, result)
        print(f"A5 {case}: {result['delivered']:.4f} sent, {result['top10_delivered']:.4f} to top ten, "
              f"{result['gap']:.4f} gap")

    fig.legend(handles=[Patch(fc=SEND, label="Sent"), Patch(fc=HELD, label="Held at entrance")],
               loc="center left", bbox_to_anchor=(.014, .054), ncol=2, frameon=False,
               fontsize=11, handlelength=1.6)
    fig.text(.96, .054, "500 rations stocked  ·  North: 0 stocked",
             ha="right", va="center", color=MUTE, fontsize=11)
    fig.savefig(FIGURES / "a5_stock_dispatch_flow.png", dpi=300, facecolor="white")
    fig.savefig(FIGURES / "a5_stock_dispatch_flow.pdf", facecolor="white",
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    exposure_map()
    dispatch_flow()
