"""Check single-backup replay totals and render stock and pre-event feeder figures."""
import csv
from collections import defaultdict
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np
from pyproj import Transformer


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/a5_expanded_single_backup_v1"
CASES = ("strict", "central", "broad")


def read(name):
    with (RUN / name).open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def verify(results):
    totals = defaultdict(lambda: np.zeros(4))
    fields = ("planned_A", "state", "scenario")
    for row in read("dispatch_by_grid.csv"):
        d, sent = float(row["supported_demand"]), float(row["delivered"])
        assert 0 <= sent <= d + 1e-5
        top = row["a4_top10"] == "True"
        totals[tuple(row[k] for k in fields)] += (d, sent, d*top, sent*top)
    assert len(results) == len(totals) == 189
    for row in results:
        d, sent, top_d, top_sent = totals[tuple(row[k] for k in fields)]
        physical = [int(row[k]) for k in ("available_A", "available_B", "at_staging", "trapped")]
        assert sum(physical) == 500 and sent <= sum(physical[:2]) + 1e-5
        np.testing.assert_allclose([d, sent, d-sent, top_sent/top_d],
                                   [float(row[k]) for k in ("demand", "delivered", "gap", "top10_coverage")],
                                   atol=1e-5, rtol=0)


def plot_stock(results):
    fig, (ax, heat) = plt.subplots(1, 2, figsize=(10.2, 3.65), layout="constrained",
                                  gridspec_kw={"width_ratios":[1.05,1]})
    splits = read("split_comparison.csv")
    x = [int(r["planned_A"]) for r in splits]
    for letter, color in (("A", "#a5442a"), ("B", "#246947")):
        y = [float(next(r["gap"] for r in results if r["scenario"] == "broad" and
                        r["state"] == letter + "_outbound_cut" and int(r["planned_A"]) == a)) for a in x]
        ax.plot(x, y, "o-", color=color, lw=1.8, markersize=4, label=f"{letter} fails")
    worst = [float(r["worst_gap"]) for r in splits]
    ax.plot(x, worst, ls="--", color="#35495a", lw=1.2, label="Worst of both")
    ax.scatter(250, worst[3], color="#142c3d", s=32, zorder=5)
    ax.set(title="A  |  Worst shortfall after arrival", xlabel="Rations initially at A (balance at B)",
           ylabel="Unmet ration equivalents", xticks=x)
    ax.grid(axis="y", alpha=.28)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.spines[["top","right"]].set_visible(False)

    states = ("both_ready","A_outbound_cut","B_outbound_cut","A_early_cap500","B_early_cap500")
    labels = ("Both ready", "A cut after receipt", "B cut after receipt", "A fails, 500 to B", "B fails, 500 to A")
    values = np.array([[100*float(next(r["top10_coverage"] for r in results if
                       r["scenario"] == case and r["state"] == state and r["planned_A"] == "250"))
                       for case in CASES] for state in states])
    heat.imshow(values, cmap="Blues", vmin=0, vmax=43, aspect="auto")
    for i, row in enumerate(values):
        for j, pct in enumerate(row):
            heat.text(j, i, f"{pct:.2f}%", ha="center", va="center", fontsize=10,
                      color="white" if pct > 24 else "#172943")
    heat.set(title="B  |  Top-ten coverage at 250/250", xticks=range(3), xticklabels=[k.title() for k in CASES],
             yticks=range(5), yticklabels=labels)
    heat.tick_params(length=0, labelsize=9)
    heat.spines[:].set_visible(False)
    fig.savefig(ROOT/"paper/figures/a5_single_backup_stress.png", dpi=270)
    plt.close(fig)


def plot_feeders():
    graph = json.loads((ROOT/"runs/a4_a5_hengzhou_scenarios_v1/osm_buffered_graph.json").read_bytes())
    sites = json.loads((ROOT/"runs/a5_expanded_backup_hubs_v1/report.json").read_bytes())["sites"]
    routes = json.loads((RUN/"feeder_routes.geojson").read_bytes())["features"]
    transform = Transformer.from_crs(4326, 32649, always_xy=True)
    colors = {"A":"#a5442a", "B":"#246947"}

    def projected(coords):
        return np.column_stack(transform.transform(*np.array(coords).T))/1000

    roads = LineCollection([projected([graph["nodes"][str(row["a"])], graph["nodes"][str(row["b"])]])
                            for row in graph["roads"]], colors="#c7cdcc", linewidths=.45)
    fig, ax = plt.subplots(figsize=(8.0, 4.2), layout="constrained")
    ax.add_collection(roads)
    extents = []
    for r in routes:
        p = r["properties"]
        if p["state"] != "baseline_peer_cut" or not p["within_45"]:
            continue
        coords = projected(r["geometry"]["coordinates"])
        extents.append(coords)
        ax.plot(*coords.T, c=colors[p["hub"]], ls="--" if p["source"]=="north" else "-",
                alpha=.9, lw=2.1, zorder=2)
    for site, label in zip(sites, ("West", "SE", "North", "East", "A", "B")):
        point = projected([[site["lon"],site["lat"]]])[0]
        failed = label in {"SE","East"}
        color = colors.get(label, "#8b3241" if failed else "#29445a")
        extents.append(np.array([point]))
        ax.scatter(*point, marker="X" if failed else "^" if label in colors else "o", c=color, s=46, zorder=3)
        ax.annotate(label, point, xytext=(6, 5), textcoords="offset points", color=color, fontsize=9, weight="bold")
    p = np.vstack(extents)
    ax.set(xlim=(p[:,0].min()-1,p[:,0].max()+2), ylim=(p[:,1].min()-1,p[:,1].max()+1),
           xlabel="UTM 49N easting (km)", ylabel="UTM 49N northing (km)", aspect="equal",
           title="Modeled pre-event feeder routes within 45 min")
    ax.grid(alpha=.15)
    ax.legend(handles=[Line2D([],[],color=colors["A"],label="West to A, 23.94 min"),
                       Line2D([],[],color=colors["B"],label="West to B, 23.33 min"),
                       Line2D([],[],color=colors["B"],ls="--",label="North to B, 38.18 min")],
              loc="upper right", frameon=True, fontsize=8)
    fig.savefig(ROOT/"paper/figures/a5_backup_feeder_routes.png", dpi=270)
    plt.close(fig)


if __name__ == "__main__":
    rows = read("scenario_results.csv")
    verify(rows)
    plot_stock(rows)
    plot_feeders()
    print("Verified 189 scenario summaries against 41,706 grid rows.")
