"""Plot paired holdout errors and modelled emergency routes from archived inputs."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import rasterio
from rasterio.warp import transform


ROOT = Path(__file__).resolve().parents[2]
FIGURES = ROOT / "paper/figures"


def paired_error_arrays():
    def read(run):
        with (ROOT / f"runs/{run}/test_comparison_per_tile.csv").open(newline="", encoding="utf-8") as stream:
            return {row["sample_id"]: row for row in csv.DictReader(stream)}

    control, transfer = read("a2_geoid_control_v1"), read("a2_geoid_transfer_v1")
    assert control.keys() == transfer.keys() and len(control) == 164
    assert all(abs(float(control[k]["valid_m2"])-float(transfer[k]["valid_m2"])) < 1e-5 for k in control)
    x = np.array([float(control[k]["absolute_error_m2"])/1e6 for k in control])
    y = np.array([float(transfer[k]["absolute_error_m2"])/1e6 for k in control])
    return x, y


def paired_errors():
    x, y = paired_error_arrays()
    improves = y < x - 1e-12
    worsens = y > x + 1e-12
    assert (improves.sum(), worsens.sum()) == (90, 74)
    fig, (ax, hist) = plt.subplots(1, 2, figsize=(8.1, 3.5), layout="constrained")
    limit = 1.06 * max(x.max(), y.max())
    ax.plot([0,limit], [0,limit], linestyle="--", color="#78878f", linewidth=1)
    palette = ("#106d65", "#ae582e")
    for mask, color, label in zip((improves, worsens), palette, ("Lower error", "Higher error"), strict=True):
        ax.scatter(x[mask], y[mask], s=21, alpha=.75, color=color, edgecolors="none",
                   label=f"{label} · {mask.sum()}")
    ax.set(title="Paired attachment holdout", xlabel="Attachment-only error (km²)",
           ylabel="Pretrained absolute error (km²)", xlim=(0, limit), ylim=(0, limit))
    ax.legend(frameon=False, loc="upper left", fontsize=11)
    delta = y - x
    bins = np.linspace(-1.01*abs(delta).max(), 1.01*abs(delta).max(), 25)
    heights, edges, bars = hist.hist(delta, bins=bins, color="#9ebac6", edgecolor="white")
    for left, right, bar in zip(edges[:-1], edges[1:], bars, strict=True):
        bar.set_facecolor(palette[0] if (left+right)/2 < 0 else palette[1])
    hist.axvline(0, color="#667983", linewidth=1, linestyle="--")
    hist.axvline(delta.mean(), color="#263941", linewidth=1.15,
                 label=f"Mean change {delta.mean():+.3f} km²")
    hist.set(title="Paired error changes",
             xlabel="Paired change in error (km²)", ylabel="Tiles")
    hist.set_ylim(top=1.17*max(heights))
    hist.legend(frameon=False, loc="upper right", fontsize=11)
    for panel in (ax, hist):
        panel.tick_params(labelsize=11, colors="#4e6371")
        panel.xaxis.label.set_size(11)
        panel.yaxis.label.set_size(11)
        panel.title.set(size=12, weight="bold", color="#172d3b")
        panel.spines[["top", "right"]].set_visible(False)
    fig.savefig(FIGURES / "a2_paired_area_errors.png", dpi=300)
    fig.savefig(FIGURES / "a2_paired_area_errors.pdf",
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def projected(points):
    lon, lat = zip(*points)
    return np.column_stack(transform("EPSG:4326", "EPSG:32649", lon, lat)) / 1000


def routes():
    reference = ROOT / "runs/a5_reachability_alternatives_v3/route_examples.geojson"
    graph = json.loads((ROOT/"runs/a4_a5_hengzhou_scenarios_v1/osm_buffered_graph.json").read_bytes())
    features = json.loads(reference.read_bytes())["features"]
    cases = ("central", "broad")
    drawn = {case: [(f["properties"], projected(f["geometry"]["coordinates"]))
                    for f in features if f["properties"]["scenario"] == case] for case in cases}
    all_points = np.concatenate([line for case in cases for _, line in drawn[case]])
    lo, hi = np.minimum(all_points.min(axis=0)-.7, [317, 2531]), np.maximum(all_points.max(axis=0)+.7, [326, 2543.5])
    node_keys = list(graph["nodes"])
    xy = dict(zip(node_keys, projected([graph["nodes"][k] for k in node_keys]), strict=True))
    background = [[xy[str(edge["a"])], xy[str(edge["b"])]] for edge in graph["roads"]
                  if any(np.all((lo-.8 <= xy[str(edge[k])]) & (xy[str(edge[k])] <= hi+.8)) for k in ("a", "b"))]
    with rasterio.open(ROOT/"runs/a3_hengzhou_water_balance_v1/water_balance_masks.tif") as ds:
        bounds = ds.bounds
        extent = (bounds.left/1000, bounds.right/1000, bounds.bottom/1000, bounds.top/1000)
        flood = {c: ds.read(ds.descriptions.index(c+"_consensus_new")+1) == 1 for c in cases}
        support = ds.read(ds.descriptions.index("central_consensus_valid")+1) == 1
    colors = {"nominal route no longer feasible": "#bd5149",
              "replanned modeled route": "#126d75", "temporary site modeled route": "#633f87"}
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 5.3), layout="constrained", sharex=True, sharey=True)
    for ax, case in zip(axes, cases, strict=True):
        ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), aspect="equal",
               xlabel="UTM 49N easting (km)", title=case.title()+" flood scenario")
        ax.add_collection(LineCollection(background, color="#bdc8ca", linewidth=.28, alpha=.60))
        rgba = np.zeros((*flood[case].shape,4))
        rgba[~support] = (.65, .68, .71, .14)
        rgba[flood[case]] = (.32, .65, .81, .68)
        ax.imshow(rgba, extent=extent, interpolation="nearest", zorder=2)
        ax.plot([extent[0],extent[1],extent[1],extent[0],extent[0]],
                [extent[2],extent[2],extent[3],extent[3],extent[2]],
                color="#737b85", linewidth=.65, linestyle=":", zorder=3)
        for props, line in drawn[case]:
            role = props["route"]
            color = colors[role]
            linestyle = "--" if role.startswith("nominal") else "-"
            ax.plot(*line.T, color=color, linewidth=1.7, linestyle=linestyle, zorder=4)
            if not role.startswith("nominal"):
                ax.scatter(*line[0], color=color, marker="s", s=23, zorder=5)
                ax.scatter(*line[-1], facecolor="white", edgecolor=color, s=24, zorder=5)
                minutes = props["estimated_minutes_including_connectors"]
                offset = (4, 5) if role.startswith("temporary") else (-5, -12)
                ax.annotate(f"{minutes:.1f} min", line[-1], xytext=offset, textcoords="offset points",
                            color=color, fontsize=8, bbox=dict(fc="white", ec="none", alpha=.85, pad=.8))
    axes[0].set_ylabel("UTM 49N northing (km)")
    items = [Patch(fc="#85bad4", label="Mapped new inundation"),
             Line2D([], [], color=colors["nominal route no longer feasible"], ls="--", label="Nominal route excluded"),
             Line2D([], [], color=colors["replanned modeled route"], label="Rerouted from entrance"),
             Line2D([], [], color=colors["temporary site modeled route"], label="Temporary-site example"),
             Line2D([], [], color="#40505a", marker="s", ls="", label="Route origin"),
             Line2D([], [], color="#40505a", marker="o", mfc="white", ls="", label="Grid connector"),
             Line2D([], [], color="#737b85", ls=":", label="Image analysis boundary"),
             Patch(fc="#e7eaeb", label="Unobserved within boundary")]
    fig.legend(handles=items, loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    fig.savefig(FIGURES/"a5_route_examples.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    paired_errors()
    routes()
