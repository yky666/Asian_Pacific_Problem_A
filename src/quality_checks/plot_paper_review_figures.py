"""Draw the manuscript workflow, the exact P1 forward path and the A3 extent comparison."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle, Wedge
from matplotlib.path import Path as DrawPath
import numpy as np

from plot_submission_decisions import paired_error_arrays


ROOT = Path(__file__).resolve().parents[2]
FIGURES = ROOT / "paper/figures"
INK = "#172d3b"
MUTE = "#4e6371"
BLUE = "#275c8b"
PURPLE = "#755682"
TEAL = "#106d65"
ORANGE = "#ae582e"
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})


def canvas(width, height, coordinates):
    fig = plt.figure(figsize=(width, height), facecolor="white")
    ax = fig.add_axes([.01, .02, .98, .96])
    ax.set(xlim=coordinates[:2], ylim=coordinates[2:])
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, color, fill, lw=.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.085",
                               fc=fill, ec=color, lw=lw))


def arrow(ax, pts, color, dashed=False):
    path = DrawPath(pts, [DrawPath.MOVETO] + [DrawPath.LINETO]*(len(pts)-1))
    ax.add_patch(FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=11,
                                 color=color, linewidth=1.1, linestyle=(0, (3, 2)) if dashed else "-",
                                 shrinkA=0, shrinkB=0))


def save(fig, name):
    fig.savefig(FIGURES / name, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def study_architecture():
    # Match the 146.4 mm A4 text block. Font sizes are final print sizes.
    fig, ax = canvas(146.4/25.4, 3.65, (0, 12, 0, 7.62))
    xs, widths = (.05, 3.95, 8.62), (3.36, 4.10, 3.33)
    colors = (BLUE, PURPLE, TEAL)
    header_fills = ("#e9f2f8", "#f0ebf4", "#e5f2ed")
    top, bottom = 3.75, .64
    for x, w, color, title in zip(xs, widths, colors, (
            "Tile-scale evidence", "Event reconstruction", "Rescue planning"), strict=True):
        ax.text(x+.02, 7.40, title, size=9.5, color=color, weight="bold", va="center")
        ax.hlines(7.17, x, x+w, color=color, alpha=.55, lw=.8)

    def module(col, y, h, title):
        x, w, color = xs[col], widths[col], colors[col]
        box(ax, x, y, w, h, "#bfcdd2", "white", lw=.65)
        box(ax, x+.065, y+h-.60, w-.13, .54, "none", header_fills[col], lw=0)
        ax.text(x+.15, y+h-.36, title, color=color, fontsize=9, weight="bold", va="center")

    def metric(col, y, label, detail):
        x, w, color = xs[col], widths[col], colors[col]
        ax.hlines(y+.86, x+.15, x+w-.15, color="#dce5e8", lw=.65)
        ax.text(x+.15, y+.58, label, size=8.1, color=color, weight="bold", va="center")
        ax.text(x+.15, y+.23, detail, size=8, color=INK, va="center")

    module(0, top, 3.14, "A1  Segmentation")
    tests = json.loads((ROOT/"runs/a1_band4_comparison_v1/summary.json").read_bytes())["test"]
    for y, label, key, color in ((5.88, "CNN", "CNN + band 4", BLUE),
                                 (5.27, "RF", "RF + band 4", "#9aa9b4")):
        value = tests[key]["iou"]
        ax.text(.23, y, label, size=8, color=INK, va="center")
        ax.barh(y, 3.0*value, left=.91, height=.25, color=color)
        ax.text(.98+3.0*value, y, f"{value:.3f}", size=8, va="center", color=INK)
    metric(0, top, "Pooled holdout IoU", "164 spatial holdout tiles")

    module(0, bottom, 2.91, "A2  Flood fusion")
    control, pretrained = paired_error_arrays()
    paired = ax.inset_axes((.31, 1.82, 2.82, .90), transform=ax.transData)
    ax.text(.31, 2.76, "Pretrained error", fontsize=7.3, color=MUTE)
    ax.text(3.15, 1.57, "Attachment-only error", fontsize=7.3, color=MUTE, ha="right")
    limit = 1.04 * max(control.max(), pretrained.max())
    paired.plot([0, limit], [0, limit], ls="--", color=MUTE, lw=.7)
    for mask, color in ((pretrained < control, TEAL), (pretrained > control, ORANGE)):
        paired.scatter(control[mask], pretrained[mask], s=5, alpha=.72, color=color, linewidths=0)
    paired.set(xlim=(0, limit), ylim=(0, limit), xticks=[], yticks=[])
    paired.spines[["top", "right"]].set_visible(False)
    for name in ("left", "bottom"):
        paired.spines[name].set_color("#acbac2")
    metric(0, bottom, "0.0729 → 0.0623 km²", "Area MAE per tile")

    module(1, bottom, 6.25, "A3  Hengzhou inundation")
    scenarios = json.loads((ROOT/"runs/a3_hengzhou_expanded_v1/coverage.json").read_bytes())["scenarios"]
    ax.text(4.12, 6.00, "New inundation (km²)", size=8.2, color=INK, weight="bold")
    for y, case, color in zip((5.46, 4.70, 3.94), ("Strict", "Central", "Broad"),
                              ("#bdabc6", PURPLE, "#524262"), strict=True):
        value = scenarios[case.lower()]["extended"]["new_km2"]
        ax.text(4.12, y, case, size=8, va="center", color=INK)
        ax.barh(y, 1.82*value/60, left=5.35, height=.29, color=color)
        ax.text(5.42+1.82*value/60, y, f"{value:.2f}", size=8, va="center", color=INK)
    ax.hlines(3.39, 4.12, 7.88, color="#dce5e8", lw=.65)
    ax.text(4.12, 2.90, "Shared radar coverage", size=8, color=INK)
    ax.text(4.12, 2.29, "163.01 km²", size=12, color=PURPLE, weight="bold")
    metric(1, bottom, "24.38 km² newly flooded", "Central radar scenario")

    module(2, top, 3.14, "A4  Disaster severity")
    with (ROOT/"runs/q4_team_13_v1/q4_model_13.csv").open(encoding="utf-8-sig", newline="") as file:
        top_grids = list(csv.DictReader(file))[:10]
    cells = np.array([tuple(map(int, row["unit_id"].rsplit("_", 2)[1:])) for row in top_grids])
    cells -= cells.min(axis=0)
    step = min(2.95/(cells[:, 0].max()+1), 1.59/(cells[:, 1].max()+1))
    for rank, (x, y) in enumerate(cells, 1):
        left, lower = 9.14+x*step, 4.70+y*step
        ax.add_patch(Rectangle((left,lower),step,step,facecolor=TEAL,edgecolor="white",lw=.8))
        ax.text(left+step/2,lower+step/2,str(rank),size=8,ha="center",va="center",color="white")
    metric(2, top, "174 assessed grids", "13 severity indicators")

    module(2, bottom, 2.91, "A5  Relief dispatch")
    report = json.loads((ROOT/"runs/a5_expanded_plans_v1/report.json").read_bytes())
    plan = next(p for p in report["plans"] if (p["plan"],p["network"]) == ("current","wet_closure"))
    labels = ("West retained", "Southeast sent")
    stocks = plan["stock"]
    used = dict(zip(stocks, plan["scenarios"]["broad"]["used_stock_by_site"], strict=True))
    amounts = (stocks["west_ingress"]-used["west_ingress"], used["southeast_ingress"])
    for y, label, count, color in zip((2.58, 1.93), labels, amounts, ("#a1adb8", TEAL), strict=True):
        ax.text(8.78,y+.17,label,size=8,color=INK)
        ax.barh(y,2.13*count/284,left=8.79,height=.23,color=color)
        ax.text(8.85+2.13*count/284,y,f"{count:.0f}",size=8,va="center",color=INK)
    metric(2, bottom, "284 held · 216 sent", "Broad case, 500 rations")

    arrow(ax, [(3.43, 2.40), (3.92, 2.40)], PURPLE, dashed=True)
    # Both downstream analyses share the radar masks and their observation support.
    ax.plot([8.06, 8.32, 8.32, 8.32], [3.45, 3.45, 5.18, 2.20], color=TEAL, lw=1.15)
    arrow(ax, [(8.32, 5.18), (8.59, 5.18)], TEAL)
    arrow(ax, [(8.32, 2.20), (8.59, 2.20)], TEAL)

    arrow(ax, [(.10, .20), (.49, .20)], PURPLE, dashed=True)
    ax.text(.64, .20, "Frozen P1 transfer check", size=8.25, color=INK, va="center")
    arrow(ax, [(6.11, .20), (6.52, .20)], TEAL)
    ax.text(6.69, .20, "Radar scenarios for A4 and A5", size=8.25, color=INK, va="center")
    save(fig, "workflow_revised.pdf")


def p1_network():
    fig, ax = canvas(11.1, 3.85, (0, 12.4, 0, 4.6))

    def node(x, y, w, h, title, subtitle, color, fill):
        box(ax, x, y, w, h, color, fill)
        ax.text(x+w/2, y+h*.77, title, size=10.6, weight="bold", color=INK, va="center", ha="center")
        ax.text(x+w/2, y+h*.37, subtitle, size=9.3, color=MUTE, va="center", ha="center", linespacing=1.3)

    blue_fill, green_fill = "#eaf2f9", "#e5f2ee"
    node(.10, 2.55, 2.15, .90, "Optical stem", "RGB + 3 water cues\n16 channels at 1/2 scale", BLUE, blue_fill)
    node(.10, 1.19, 2.15, .90, "Radar stem", "SAR + valid mask\n16 channels at 1/2 scale", BLUE, blue_fill)
    nodes = [(2.75, 2.30, "Fuse", "32 ch / 1/2", BLUE, blue_fill),
             (4.30, 1.65, "Encode", "32 ch / 1/4", BLUE, blue_fill),
             (5.85, .93, "Context", "48 ch / 1/8", BLUE, blue_fill),
             (7.40, 1.65, "Decode", "32 ch / 1/4", TEAL, green_fill),
             (8.95, 2.30, "Decode", "16 ch / 1/2", TEAL, green_fill),
             (10.50, 2.85, "Pixel head", "1 score / full scale", TEAL, green_fill)]
    for x, y, title, sub, color, fill in nodes:
        node(x, y, 1.35 if title != "Pixel head" else 1.78, .75, title, sub, color, fill)

    arrow(ax, [(2.27, 3.00), (2.48, 3.00), (2.48, 2.76), (2.72, 2.76)], BLUE)
    arrow(ax, [(2.27, 1.65), (2.48, 1.65), (2.48, 2.57), (2.72, 2.57)], BLUE)
    for left, right in zip(nodes[:-1], nodes[1:], strict=True):
        arrow(ax, [(left[0]+1.36, left[1]+.36), (right[0]-.025, right[1]+.36)], right[4])
    skips = [(.54, 4.27, 11.39, 3.63, 4.27, "Full-scale shortcut: RGB, SAR and water cues"),
             (3.42, 3.07, 9.62, 3.07, 3.53, "Fused features at 1/2 scale"),
             (4.98, 2.42, 8.08, 2.42, 2.82, "Encoder features at 1/4 scale")]
    for x1, y1, x2, y2, high, label in skips:
        path = [(x1, high), (x2, high), (x2, y2)]
        if y1 < high:
            path.insert(0, (x1, y1))
        arrow(ax, path, PURPLE, dashed=True)
        ax.text((x1+x2)/2, high+.09, label, size=9.5, color=PURPLE, ha="center", va="bottom")
    ax.hlines(.61, .10, 12.25, color="#c8d5db", lw=.7)
    ax.text(.11, .31, "Training: masked weighted BCE + soft Dice", size=10, color=INK, va="center")
    ax.text(12.23, .31, "Bilinear upsampling  ·  Dashed: skip paths", size=10, color=MUTE, ha="right", va="center")
    save(fig, "p1_network_revised.pdf")


def area_comparison():
    stats = json.loads((ROOT/"runs/a3_hengzhou_expanded_v1/coverage.json").read_bytes())
    cases = ("Strict", "Central", "Broad")
    rows = [stats["scenarios"][name.lower()] for name in cases]
    total = np.array([row["extended"]["new_km2"] for row in rows])
    outside = np.array([row["additional"]["new_km2"] for row in rows])
    net = [row["extended"]["net_km2"] for row in rows]
    inside = total - outside
    coverage = rows[0]["extended"]["valid_km2"]
    assert all(row["extended"]["valid_km2"] == coverage for row in rows)
    unknown = stats["extent_km2"]-coverage

    expected = [[2.09, 5.01, 14.88], [12.64, 24.38, 57.67], [10.62, 21.43, 55.38]]
    np.testing.assert_allclose([inside,total,net], expected, atol=.005, rtol=0)
    fig = plt.figure(figsize=(146.4/25.4, 1.96), facecolor="white")
    area = fig.add_axes([.123,.218,.543,.615])
    fig.text(.016,.92,"Inundation by scenario (km²)",fontsize=9.4,weight="bold",color=INK)
    y = np.arange(len(cases))
    area.hlines(y,inside,total,color="#acbec9",linewidth=1.35)
    area.scatter(inside,y,marker="o",s=32,fc="white",ec=BLUE,lw=1,zorder=3)
    area.scatter(total,y,marker="o",s=36,color=TEAL,zorder=3)
    area.scatter(net,y,marker="D",s=22,fc="white",ec=PURPLE,lw=1,zorder=3)
    for i in range(len(cases)):
        for value,color,shift,align in (
            (inside[i],BLUE,-.23,"bottom"),(total[i],TEAL,-.23,"bottom"),(net[i],PURPLE,.24,"top")
        ):
            area.text(value,i+shift,f"{value:.2f}",va=align,ha="center",fontsize=8.1,color=color,weight="bold")
    area.set(yticks=y,yticklabels=cases,ylim=(2.54,-.51),xlim=(0,62.5),xticks=[0,15,30,45,60])
    area.grid(axis="x",lw=.65,color="#dce5e8")
    area.set_axisbelow(True)
    area.spines[["left","right","top"]].set_visible(False)
    area.spines["bottom"].set_color("#a8b7be")
    area.tick_params(length=0,pad=4,labelsize=8,color=MUTE,labelcolor=MUTE)
    for label in area.get_yticklabels():
        label.set(weight="bold",color=INK)

    obs = coverage/stats["extent_km2"]
    support = fig.add_axes([.704,.032,.283,.93])
    support.set(xlim=(0,1),ylim=(0,1))
    support.axis("off")
    box(support,0,0,1,1,"none","#eef5f7",lw=0)
    support.text(.075,.894,"Radar observation",fontsize=9.4,color=INK,weight="bold")
    support.text(.075,.776,"Expanded window",fontsize=7.9,color=MUTE)
    ring = fig.add_axes([.771,.385,.146,.363])
    ring.set(xlim=(-1.15,1.15),ylim=(-1.15,1.15),aspect="equal")
    ring.axis("off")
    ring.add_patch(Wedge((0,0),1,0,360,width=.20,fc="#d3dee3",ec="none"))
    ring.add_patch(Wedge((0,0),1,90-360*obs,90,width=.20,fc=TEAL,ec="none"))
    ring.text(0,.13,f"{obs:.0%}",size=12.6,color=TEAL,weight="bold",ha="center",va="center")
    ring.text(0,-.31,"observed",size=6.8,color=MUTE,ha="center",va="center")
    support.text(.075,.274,f"{coverage:.2f} km² observed",size=8.2,color=TEAL,weight="bold")
    support.text(.075,.158,f"{unknown:.2f} km² unknown",size=7.9,color=MUTE)
    support.text(.075,.063,f"{stats['extent_km2']:.2f} km² total",size=7.9,color=MUTE)

    for x, marker, color, label in (
        (.025,"○",BLUE,"New in core"),(.205,"●",TEAL,"New in full window"),
        (.442,"◇",PURPLE,"Net gain in full window"),
    ):
        fig.text(x,.027,marker,fontsize=9,color=color,va="bottom")
        fig.text(x+.026,.027,label,fontsize=7.2,color=INK,va="bottom")
    save(fig, "a3_area_revised.pdf")


def grade_distribution():
    """Show Grade IV prevalence over the common set of eligible grids."""
    audit = json.loads((ROOT/"runs/q4_team_13_v1/handoff_audit.json").read_bytes())
    total = audit["q4_eligible"]
    assert total == 174
    fig, ax = canvas(146.4/25.4, 1.24, (0, 12, 0, 2.50))
    positions = np.arange(total)
    for i, case in enumerate(("strict", "central", "broad")):
        x = .08 + 4*i
        row = audit["scenario_replay"][case]
        count = row["grade_counts"][3]
        box(ax, x, .37, 3.78, 2.05, "#bfcdd2", "white", lw=.6)
        ax.text(x+.16, 2.20, case.title(), fontsize=8, weight="bold", color=PURPLE, va="center")
        ax.text(x+3.58, 2.18, f"{count}", fontsize=9, weight="bold", color=PURPLE, ha="right", va="center")
        ax.text(x+3.58, 1.91, f"{count/total:.1%}", fontsize=7.2, color=MUTE, ha="right", va="center")
        ax.scatter(x+.20+.198*(positions%18), 1.66-.126*(positions//18),
                   c=np.where(positions<count, PURPLE, "#cad8df"), s=4.5, linewidths=0)
    for x, color, label in ((.11, PURPLE, "Grade IV"), (2.60, "#cad8df", "Other eligible grids")):
        ax.scatter(x, .12, c=color, s=12, linewidths=0)
        ax.text(x+.14, .12, label, fontsize=7.2, color=MUTE, va="center")
    ax.text(11.78, .12, "Each dot is one eligible grid", fontsize=7.2, color=MUTE, va="center", ha="right")
    save(fig, "q4_grade_revised.pdf")


if __name__ == "__main__":
    study_architecture()
    p1_network()
    area_comparison()
    grade_distribution()
