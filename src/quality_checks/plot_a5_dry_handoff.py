"""Plot the screened grid-six receiving cells, road traces and delivery sensitivity."""
import csv
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np
from pyproj import Transformer
from rasterio.transform import array_bounds

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/data"))
from replay_a5_dry_handoff import CASES, FIVE, SEVEN, screen

RUN = ROOT / "runs/a5_grid6_handoff_v2"
MODES = ("unverified_connector", "dry_handoff_conditional", "dry_approach_conditional")
HUB_COLOR = {"A": "#bb4930", "B": "#167451"}
POLICY = "134_0_67_57_10"


def main():
    _, screens = screen(ROOT)
    features = json.loads((RUN / "routes.geojson").read_bytes())["features"]
    project = Transformer.from_crs(4326, 32649, always_xy=True)
    fig = plt.figure(figsize=(10, 5.85), layout="constrained")
    gs = fig.add_gridspec(3, 3, height_ratios=(3, .36, 2.45))
    for i, case in enumerate(CASES):
        ax = fig.add_subplot(gs[0, i])
        transform, dry, _, terminal, _, _ = screens[case]
        west, south, east, north = array_bounds(*dry.shape, transform)
        ax.imshow(np.where(terminal, 2, np.where(dry, 1, 0)),
                  extent=(west, east, south, north),
                  cmap=ListedColormap(["#a2b8ca", "#f4f1e9", "#c8debb"]), vmin=0, vmax=2)
        ax.add_patch(Rectangle((331000, 2533000), 1000, 1000, fill=False, lw=1.1, edgecolor="#242f3c"))
        for feature in features:
            meta = feature["properties"]
            if (meta["scenario"], meta["road_plan"], meta["AB_state"]) != (case, FIVE, "AB_ready"):
                continue
            x, y = project.transform(*np.array(feature["geometry"]["coordinates"]).T)
            color = HUB_COLOR[meta["hub"]]
            screened = meta["mode"] == "dry_approach_conditional"
            if meta["kind"] == "conditional_road":
                ax.plot(x, y, color=color, lw=1.6, ls="-" if screened else "--", alpha=.85)
            elif not screened:
                ax.scatter(x[0], y[0], facecolor="white", edgecolor=color, linewidth=1.4, s=33, zorder=5)
                ax.annotate(meta["hub"], (x[0], y[0]), (6, 5), textcoords="offset points", fontsize=8, color=color)
        ax.set(xlim=(330750, 332250), ylim=(2532750, 2534250), title=case.title(), xticks=[], yticks=[])
        ax.plot([330834, 331084], [2532822]*2, lw=2, c="#242f3c")
        ax.text(330959, 2532860, "250 m", ha="center", fontsize=7)
        ax.text(332170, 2534180, "N", ha="center", va="center", fontsize=8)
        ax.spines[:].set_color("#b6b8ba")
    key = fig.add_subplot(gs[1, :])
    key.axis("off")
    key.legend(handles=[Patch(color="#a2b8ca", label="Water or unknown"), Patch(color="#c8debb", label="Receiving cells"),
        Line2D([], [], color="#30363d", ls="--", label="Conditional road"),
        Line2D([], [], color="#30363d", label="Screened road"),
        Line2D([], [], marker="o", mfc="white", color="#30363d", ls="none", label="Road handoff / source hub")],
        loc="center", ncols=5, frameon=False, fontsize=8)
    with (RUN / "outcomes.csv").open(newline="", encoding="utf8") as f:
        records = {(r["plan"],r["mode"],r["AB_state"],r["scenario"]):float(r["target_delivered"])
                   for r in csv.DictReader(f) if r["policy"]==POLICY and r["level"]=="full"}
    for j, state in enumerate(("AB_ready", "A_cut", "B_cut")):
        ax = fig.add_subplot(gs[2, j])
        config = [(FIVE, MODES[0]), (SEVEN, MODES[0]), (FIVE, MODES[1]), (SEVEN, MODES[1]),
                  (FIVE, MODES[2]), (SEVEN, MODES[2])]
        for i, (case, color) in enumerate(zip(CASES, ("#386789", "#267d5d", "#bf8b49"))):
            quantity = [records[p, m, state, case] for p, m in config]
            x = np.arange(len(config)) + (i-1)*.24
            ax.bar(x, quantity, width=.22, color=color, label=case.title())
            ax.plot(x, np.maximum(np.array(quantity),.05), "_", color=color, ms=4, ls="none")
        ax.set(ylim=(0, 116), xticks=np.arange(6),
               xticklabels=["5 / V","7 / V","5 / H","7 / H","5 / S","7 / S"],
               title=("A and B available","A unavailable","B unavailable")[j])
        ax.grid(axis="y", color="#d9ddd9", lw=.6)
        ax.set_axisbelow(True)
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        if j==0:
            ax.set_ylabel("Grid delivery (rations)", fontsize=9)
        if j==2:
            ax.legend(frameon=False, fontsize=7, loc="upper right")
    fig.savefig(ROOT / "paper/figures/a5_dry_handoff.png", dpi=250, facecolor="white")


if __name__ == "__main__":
    main()
