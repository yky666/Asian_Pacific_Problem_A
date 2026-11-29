"""Draw the manuscript workflow, the exact P1 forward path and the A3 extent comparison."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.path import Path as DrawPath
import numpy as np
from PIL import Image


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


def thumbnail(ax, source, crop, placement):
    """Place a documented crop of an archived result at native aspect ratio."""
    with Image.open(FIGURES / source) as img:
        w, h = img.size
        pixels = tuple(round(v * (w if i % 2 == 0 else h)) for i, v in enumerate(crop))
        data = np.asarray(img.crop(pixels).convert("RGB"))
    inset = ax.inset_axes(placement, transform=ax.transData)
    inset.imshow(data, interpolation="antialiased")
    inset.axis("off")


def study_architecture():
    fig, ax = canvas(10.8, 5.50, (0, 12, 0, 6.12))
    colors = (BLUE, PURPLE, TEAL)
    xs = (.10, 3.88, 8.53)
    widths = (3.36, 4.14, 3.36)
    top, bottom = 3.04, .37
    for x, w, color, title in zip(xs, widths, colors, (
            "Attachment evidence", "Event reconstruction", "Response decisions"), strict=True):
        ax.text(x+.01, 5.95, title, size=13.2, color=color, weight="bold", va="center")
        ax.hlines(5.70, x, x+w, color=color, alpha=.35, lw=.85)

    def module(col, y, h, tag, title):
        x, w, color = xs[col], widths[col], colors[col]
        box(ax, x, y, w, h, "#bfcdd2", "white", lw=.75)
        ax.plot([x+.12, x+w-.12], [y+h-.055]*2, color=color, lw=2.05, solid_capstyle="round")
        ax.text(x+.17, y+h-.29, tag, color=color, fontsize=11.6, fontweight="bold", va="center")
        ax.text(x+.65, y+h-.29, title, color=INK, fontsize=11.5, fontweight="bold", va="center")

    def metric(col, y, title, subtitle):
        x, w, color = xs[col], widths[col], colors[col]
        ax.hlines(y+.60, x+.15, x+w-.15, color="#e0e7e9", lw=.7)
        ax.text(x+.17, y+.43, title, size=10.3, color=color, weight="bold", va="center")
        ax.text(x+.17, y+.19, subtitle, size=8.8, color=MUTE, va="center")

    module(0, top, 2.48, "A1", "Segmentation")
    examples = "a1_cnn_rf_test_examples.png"
    for i, (left, right, label) in enumerate(((.010, .149, "RGB"),
                                               (.179, .314, "Reference"),
                                               (.854, .987, "CNN errors"))):
        x = .26 + i*1.03
        thumbnail(ax, examples, (left, .075, right, .430), (x, 3.87, .94, 1.08))
        ax.text(x+.47, 3.78, label, color=MUTE, size=8.65, ha="center")
    metric(0, top, "0.534 IoU on 164 held-out tiles", "Tile 1854: RGB, reference and CNN errors")

    module(0, bottom, 2.48, "A2", "Fusion and intensity")
    thumbnail(ax, "a2_paired_area_errors.png", (.005, .006, .995, .985), (.22, .99, 3.10, 1.31))
    metric(0, bottom, "MAE 0.0729 → 0.0623 km² per tile", "Paired pretraining comparison")

    module(1, bottom, 5.15, "A3", "Hengzhou inundation")
    terrain = "a3_terrain_overlay.png"
    thumbnail(ax, terrain, (.145, .160, .535, .828), (4.13, 3.31, 3.65, 1.71))
    ax.text(4.05, 3.22, "Relief and reservoir setting", size=8.8, color=MUTE)
    thumbnail(ax, terrain, (.662, .136, .974, .795), (4.22, 1.05, 2.3, 2.00))
    tx = 6.53
    ax.text(tx, 2.78, "Common support", color=TEAL, size=9.5, weight="bold")
    ax.text(tx, 2.52, "163.01 km²", color=INK, size=10)
    ax.text(tx, 2.13, "Radar scenarios", color=TEAL, size=9.5, weight="bold")
    ax.text(tx, 1.84, "Strict\nCentral\nBroad", color=MUTE, va="top", size=9, linespacing=1.35)
    metric(1, bottom, "24.38 km² central new inundation", "Terrain and full-window plan view")

    module(2, top, 2.48, "A4", "Disaster severity")
    thumbnail(ax, "a4_exposure_priority_roads.png", (.385, .547, .654, .733), (8.77, 3.75, 2.88, 1.25))
    metric(2, top, "174 assessed grids · 13 indicators", "Central priority corridor")

    module(2, bottom, 2.48, "A5", "Relief dispatch")
    thumbnail(ax, "a5_stock_dispatch_flow.png", (.687, .199, .974, .511), (8.72, 1.11, 2.95, 1.18))
    metric(2, bottom, "500 rations · scenario dispatch", "Broad case: sent versus held at entrances")

    arrow(ax, [(3.48, 1.59), (3.85, 1.59)], PURPLE, dashed=True)
    ax.plot([8.03, 8.26, 8.26, 8.26], [2.94, 2.94, 4.25, 1.59], color=TEAL, lw=1.02)
    arrow(ax, [(8.26, 4.25), (8.50, 4.25)], TEAL)
    arrow(ax, [(8.26, 1.59), (8.50, 1.59)], TEAL)

    arrow(ax, [(.16, .12), (.53, .12)], PURPLE, dashed=True)
    ax.text(.67, .12, "Frozen P1 transfer check", size=8.8, color=MUTE, va="center")
    arrow(ax, [(6.36, .12), (6.73, .12)], TEAL)
    ax.text(6.88, .12, "Radar masks and support for planning", size=8.8, color=MUTE, va="center")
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
    study_architecture()
    p1_network()
    area_comparison()
