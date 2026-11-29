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


def thumbnail(ax, source, crop, placement):
    """Place a documented crop of an archived result at native aspect ratio."""
    with Image.open(FIGURES / source) as img:
        w, h = img.size
        pixels = tuple(round(v * (w if i % 2 == 0 else h)) for i, v in enumerate(crop))
        data = np.asarray(img.crop(pixels).convert("RGB"))
    inset = ax.inset_axes(placement, transform=ax.transData)
    # Embed the original crop pixels in vector exports instead of filtering at figure DPI.
    inset.imshow(data, interpolation="none")
    inset.axis("off")


def study_architecture():
    # Match the 146.4 mm A4 text block. Font sizes are final print sizes.
    fig, ax = canvas(146.4/25.4, 3.65, (0, 12, 0, 7.62))
    xs, widths = (.05, 3.95, 8.62), (3.36, 4.10, 3.33)
    colors = (BLUE, PURPLE, TEAL)
    top, bottom = 3.75, .64
    for x, w, color, title in zip(xs, widths, colors, (
            "Tile-scale evidence", "Event reconstruction", "Rescue planning"), strict=True):
        ax.text(x+.02, 7.40, title, size=9.5, color=color, weight="bold", va="center")
        ax.hlines(7.17, x, x+w, color=color, alpha=.55, lw=.8)

    def module(col, y, h, title):
        x, w, color = xs[col], widths[col], colors[col]
        box(ax, x, y, w, h, "#bfcdd2", "white", lw=.65)
        ax.hlines(y+h-.05, x+.08, x+w-.08, color=color, lw=1.65)
        ax.text(x+.15, y+h-.36, title, color=color, fontsize=9, weight="bold", va="center")

    def metric(col, y, label, detail):
        x, w, color = xs[col], widths[col], colors[col]
        ax.hlines(y+.86, x+.15, x+w-.15, color="#dce5e8", lw=.65)
        ax.text(x+.15, y+.58, label, size=8.1, color=color, weight="bold", va="center")
        ax.text(x+.15, y+.23, detail, size=8, color=INK, va="center")

    module(0, top, 3.14, "A1  Segmentation")
    examples = "a1_cnn_rf_test_examples.png"
    for i, (left, right, label) in enumerate(((.010, .149, "RGB"), (.179, .314, "Label"),
                                               (.854, .987, "Error"))):
        x = .13 + i*1.08
        thumbnail(ax, examples, (left, .075, right, .430), (x, 4.99, 1.03, 1.26))
        ax.text(x+.515, 4.82, label, color=INK, size=8, ha="center")
    metric(0, top, "CNN IoU 0.534", "164 spatial holdout tiles")

    module(0, bottom, 2.91, "A2  Flood fusion")
    control, pretrained = paired_error_arrays()
    paired = ax.inset_axes((.31, 1.62, 2.82, 1.27), transform=ax.transData)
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
    terrain = "a3_terrain_overlay.png"
    thumbnail(ax, terrain, (.145, .160, .560, .828), (4.10, 4.26, 3.8, 1.98))
    thumbnail(ax, terrain, (.662, .136, .974, .824), (4.09, 1.58, 2.25, 2.49))
    ax.text(6.43, 3.63, "Shared radar\ncoverage", size=8, color=INK, va="top",
            linespacing=1.13)
    ax.text(6.43, 2.69, "163.01 km²", size=8.3, color=PURPLE, weight="bold")
    metric(1, bottom, "24.38 km² newly flooded", "Central radar scenario")

    module(2, top, 3.14, "A4  Disaster severity")
    thumbnail(ax, "a4_exposure_priority_roads.png", (.385, .540, .654, .735), (8.72, 4.68, 3.13, 1.59))
    metric(2, top, "174 assessed grids", "13 severity indicators")

    module(2, bottom, 2.91, "A5  Relief dispatch")
    thumbnail(ax, "a5_stock_dispatch_flow.png", (.683, .202, .982, .507), (8.72, 1.51, 3.11, 1.43))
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

    fig = plt.figure(figsize=(9.8, 3.25), facecolor="white")
    area = fig.add_axes([.095, .24, .56, .60])
    support = fig.add_axes([.72, .24, .26, .60])
    y = np.arange(len(cases))
    area.barh(y, inside, height=.51, color=BLUE, label="Inside original box")
    area.barh(y, outside, left=inside, height=.51, color="#409387", label="Added area")
    area.scatter(net, y, marker="D", s=31, fc="white", ec=INK, lw=1.1, zorder=3, label="Net water gain")
    for i, value in enumerate(total):
        area.text(value+1.0, i, f"{value:.2f}", va="center", size=12.7, color=INK, weight="bold")
    area.set(yticks=y, yticklabels=cases, ylim=(2.55,-.55), xlim=(0, 67), xticks=[0, 15, 30, 45, 60],
             xlabel="Area (km²)")
    area.set_title("New inundation by footprint", loc="left", fontweight="bold", color=INK, size=12)
    area.grid(axis="x", lw=.6, color="#dce5e8")
    area.set_axisbelow(True)
    area.spines[["left","top","right"]].set_visible(False)
    area.spines["bottom"].set_color("#a8b7be")
    area.tick_params(length=0, labelsize=12, colors=MUTE)
    area.xaxis.label.set(color=MUTE, fontsize=12)

    support.axis("off")
    support.set(xlim=(0,1), ylim=(0,1))
    support.set_title("Expanded window support", loc="left", fontweight="bold", color=INK, size=12)
    obs = coverage/(coverage+unknown)
    support.add_patch(Rectangle((0,.60), obs, .13, fc=TEAL, ec="none"))
    support.add_patch(Rectangle((obs,.60), 1-obs, .13, fc="#d9d8e2", ec="none"))
    support.text(0,.84,f"{obs:.0%} observed", size=14, color=TEAL, weight="bold")
    support.text(0,.42,f"{coverage:.2f} km² valid", size=12.8, color=INK)
    support.text(0,.27,f"{unknown:.2f} km² unknown", size=12.8, color=MUTE)
    fig.legend(*area.get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(.085,.035),
               frameon=False, ncol=3, fontsize=11.6, handlelength=1.4, columnspacing=1.2)
    save(fig, "a3_area_revised.pdf")


if __name__ == "__main__":
    study_architecture()
    p1_network()
    area_comparison()
