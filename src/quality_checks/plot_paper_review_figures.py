"""Draw the manuscript workflow, the exact P1 forward path and the A3 extent comparison."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.path import Path as DrawPath
import numpy as np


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


def workflow():
    fig, ax = canvas(10.5, 3.65, (0, 12, 0, 4))
    palette = [("#e7f0f9", BLUE), ("#f0e8f4", PURPLE), ("#e6f2ee", TEAL)]
    xs = [.12, 4.23, 8.34]
    for x, (fill, color), title in zip(xs, palette, ("Attachment experiments", "Hengzhou event", "Emergency planning"), strict=True):
        ax.text(x, 3.79, title, size=13.5, color=color, weight="bold", va="center")
        ax.hlines(3.53, x, x+3.52, color=color, lw=1.0, alpha=.4)

    def card(col, y, tag, title, subtitle):
        x = xs[col]
        fill, color = palette[col]
        box(ax, x, y, 3.52, 1.16, "#c3d0d3", fill)
        box(ax, x+.16, y+.73, .53, .27, color, color, 0)
        ax.text(x+.425, y+.865, tag, size=9, color="white", weight="bold", va="center", ha="center")
        ax.text(x+.82, y+.865, title, size=11.8, color=INK, weight="bold", va="center")
        ax.text(x+.16, y+.49, subtitle, size=10.0, color=MUTE, va="top", linespacing=1.4)

    card(0, 2.18, "A1", "Map inundation", "CNN, RF and Lee benchmark\nSpatial holdout on Attachment 1")
    card(0, .64, "A2", "Fuse inputs and grade", "P1 adds pre-event water cues\nFour tiers from training quantiles")
    card(1, 2.18, "A3", "Test P1 on event scenes", "Frozen attachment checkpoint\nCommon optical and radar support")
    card(1, .64, "A3", "Build radar scenarios", "4 July water + two 7 July radars\nStrict, central and broad flood masks")
    card(2, 2.18, "A4", "Assess 1 km grids", "13-indicator DSI grades\nExposure and road intersections")
    card(2, .64, "A5", "Allocate 500 rations", "Scenario demand, rank and routes\nMILP dispatch and fallback")
    arrow(ax, [(1.88, 2.16), (1.88, 1.82)], BLUE)
    arrow(ax, [(3.66, 1.24), (3.92, 1.24), (3.92, 2.76), (4.20, 2.76)], BLUE)
    arrow(ax, [(7.77, 2.91), (8.30, 2.91)], PURPLE, dashed=True)
    arrow(ax, [(7.77, 1.23), (8.03, 1.23), (8.03, 2.57), (8.30, 2.57)], TEAL)
    arrow(ax, [(10.10, 2.16), (10.10, 1.82)], TEAL)
    arrow(ax, [(.15, .30), (.61, .30)], TEAL)
    ax.text(.78, .30, "Masks and exposure used for dispatch", size=9.6, color=MUTE, va="center")
    arrow(ax, [(6.63, .30), (7.09, .30)], PURPLE, dashed=True)
    ax.text(7.25, .30, "Separate P1 exposure cross-check", size=9.6, color=MUTE, va="center")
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

    fig = plt.figure(figsize=(9.8, 3.25), facecolor="white")
    area = fig.add_axes([.095, .24, .56, .60])
    support = fig.add_axes([.72, .24, .26, .60])
    y = np.arange(len(cases))
    area.barh(y, inside, height=.51, color=BLUE, label="Inside original box")
    area.barh(y, outside, left=inside, height=.51, color="#409387", label="Added area")
    area.scatter(net, y, marker="D", s=31, fc="white", ec=INK, lw=1.1, zorder=3, label="Net water gain")
    for i, value in enumerate(total):
        area.text(value+1.0, i, f"{value:.2f}", va="center", size=10, color=INK, weight="bold")
    area.set(yticks=y, yticklabels=cases, ylim=(2.55,-.55), xlim=(0, 67), xticks=[0, 15, 30, 45, 60],
             xlabel="Area (km²)")
    area.set_title("New inundation by footprint", loc="left", fontweight="bold", color=INK, size=12)
    area.grid(axis="x", lw=.6, color="#dce5e8")
    area.set_axisbelow(True)
    area.spines[["left","top","right"]].set_visible(False)
    area.spines["bottom"].set_color("#a8b7be")
    area.tick_params(length=0, labelsize=9, colors=MUTE)
    area.xaxis.label.set_color(MUTE)

    support.axis("off")
    support.set(xlim=(0,1), ylim=(0,1))
    support.set_title("Expanded window support", loc="left", fontweight="bold", color=INK, size=12)
    obs = coverage/(coverage+unknown)
    support.add_patch(Rectangle((0,.60), obs, .13, fc=TEAL, ec="none"))
    support.add_patch(Rectangle((obs,.60), 1-obs, .13, fc="#d9d8e2", ec="none"))
    support.text(0,.84,f"{obs:.0%} observed", size=14, color=TEAL, weight="bold")
    support.text(0,.42,f"{coverage:.2f} km² common support", size=9.7, color=INK)
    support.text(0,.27,f"{unknown:.2f} km² unknown", size=9.7, color=MUTE)
    fig.legend(*area.get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(.085,.035),
               frameon=False, ncol=3, fontsize=9, handlelength=1.4, columnspacing=1.2)
    save(fig, "a3_area_revised.pdf")


if __name__ == "__main__":
    workflow()
    p1_network()
    area_comparison()
