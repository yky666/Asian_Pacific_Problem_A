"""Draw the P1 Fusion model implemented in src/a2/research_torch.py."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "paper/figures/a2_p1_architecture.png"


def draw():
    config = ROOT / "configs/experiments/a2_research_v1.json"
    width = json.loads(config.read_text(encoding="utf-8"))["channels"]
    fig, ax = plt.subplots(figsize=(11.5, 5.95))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ink, encoder, decoder, skip = "#193543", "#24647c", "#196953", "#6a4977"

    def card(x, top, w, h, title, lines, color, font=12.5):
        head = .053
        ax.add_patch(Rectangle((x, top-h), w, h, ec=color, fc="white", lw=1.05))
        ax.add_patch(Rectangle((x, top-head), w, head, fc=color, ec="none"))
        ax.text(x+.012, top-head/2, title, color="white", fontsize=font+.4,
                fontweight="bold", va="center")
        for i, line in enumerate(lines):
            ax.text(x+.012, top-head-.032-i*.043, line, color=ink, fontsize=font, va="center")

    def arrow(points, color, dashed=False):
        pattern = "--" if dashed else "-"
        if len(points) > 2:
            xs, ys = zip(*points[:-1])
            ax.plot(xs, ys, color=color, lw=1.6, ls=pattern)
        ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>",
                                     mutation_scale=12, lw=1.6, ls=pattern,
                                     color=color, shrinkA=0, shrinkB=0))

    ax.text(.023, .964, "P1 dual-stream segmentation", color=ink, fontsize=17, fontweight="bold", va="center")
    ax.text(.977, .964, "Spatial scale relative to the input image", color=ink, fontsize=12.3,
            ha="right", va="center")

    card(.023, .900, .232, .170, "Optical stem", (
        "RGB + 3 water maps", f"6 → {width} channels · ½ scale",
    ), encoder)
    card(.023, .701, .232, .170, "Radar stem", (
        "SAR + valid mask", f"2 → {width} channels · ½ scale",
    ), encoder)
    card(.286, .835, .152, .195, "Stem fusion", (
        "Concatenate", f"{2*width} ch. · ½ scale",
    ), encoder)
    card(.481, .835, .152, .195, "Middle block", (
        "Downsample ×2", f"{2*width} ch. · ¼ scale",
    ), encoder)
    card(.676, .835, .155, .195, "Context block", (
        "Downsample ×2", f"{3*width} ch. · ⅛ scale",
    ), encoder)
    arrow([(.258,.814),(.273,.814),(.273,.759),(.282,.759)], encoder)
    arrow([(.258,.615),(.273,.615),(.273,.713),(.282,.713)], encoder)
    arrow([(.442,.734),(.477,.734)], encoder)
    arrow([(.637,.734),(.672,.734)], encoder)

    card(.676, .478, .185, .200, "¼-scale decoder", (
        "Upsample + middle", f"{5*width} → {2*width} channels",
    ), decoder)
    card(.473, .478, .167, .200, "½-scale decoder", (
        "Upsample + stems", f"{4*width} → {width} channels",
    ), decoder)
    card(.265, .478, .173, .200, "Full-scale head", (
        "Up ×2 + 7 inputs", f"{width+7} → {width} → 1 logit",
    ), decoder)
    card(.023, .478, .201, .200, "Inundation score", (
        "Sigmoid at inference", "One score per pixel",
    ), decoder)
    arrow([(.754,.635),(.754,.482)], decoder)
    arrow([(.672,.373),(.644,.373)], decoder)
    arrow([(.469,.373),(.442,.373)], decoder)
    arrow([(.261,.373),(.228,.373)], decoder)
    arrow([(.362,.635),(.362,.528),(.562,.528),(.562,.482)], skip, dashed=True)
    arrow([(.557,.635),(.557,.569),(.808,.569),(.808,.482)], skip, dashed=True)

    card(.023, .205, .298, .130, "Training objective", (
        "Masked weighted BCE + soft Dice loss",
    ), skip, font=11.9)
    arrow([(.305,.274),(.305,.241),(.169,.241),(.169,.209)], skip, dashed=True)
    card(.390, .205, .471, .130, "Full-scale input shortcut   x[:7]", (
        "RGB, SAR and the three water evidence maps",
    ), skip, font=11.9)
    arrow([(.386,.143),(.352,.143),(.352,.274)], skip, dashed=True)

    ax.text(.023, .035,
            "Two 3×3 convolution–GroupNorm(4)–SiLU layers per block. Upsampling: bilinear.",
            color=ink, fontsize=10.8, va="center")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=240, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw()
