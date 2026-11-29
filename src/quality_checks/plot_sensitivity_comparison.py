"""Render sensitivity comparisons from the frozen ranking and dispatch archives."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
FIGURES = ROOT / "paper/figures"
INK = "#172d3b"
MUTE = "#4e6371"
TEAL = "#106d65"
PURPLE = "#755682"
ORANGE = "#ae582e"
BLUE = "#275c8b"
WIDTH = 146.4 / 25.4
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                     "font.size": 7.5, "text.color": INK, "axes.labelcolor": INK})


def records(run, filename="scenario_results.csv"):
    with (RUNS / run / filename).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def archive(run, filename):
    return json.loads((RUNS / run / filename).read_bytes())


def style(ax, grid_axis):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#a4b1b8")
    ax.tick_params(length=0, colors=MUTE, pad=3)
    ax.grid(axis=grid_axis, color="#e0e7e9", linewidth=.6)
    ax.set_axisbelow(True)


def save(fig, filename):
    fig.savefig(FIGURES / filename, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main_comparison(audit, stats):
    fig = plt.figure(figsize=(WIDTH, 2.68), facecolor="white")
    ranks = fig.add_axes([.265,.608,.692,.275])
    road = fig.add_axes([.275,.134,.680,.257])
    fig.text(.012,.948,"A   Spearman rank correlation",fontsize=9.6,weight="bold")
    fig.text(.012,.513,"B   Effect of road reopening",fontsize=9.6,weight="bold")

    labels = ("Layer weight ±20%", "50 weight draws", "500 m aggregation", "Strict flood", "Broad flood")
    values = [stats["w20_min"], stats["dir_min"], audit["scale"]["rho"],
              audit["scenario_replay"]["strict"]["rho"], audit["scenario_replay"]["broad"]["rho"]]
    marker_colors = [TEAL, TEAL, BLUE, PURPLE, PURPLE]
    for y, (value, color) in enumerate(zip(values, marker_colors, strict=True)):
        ranks.hlines(y, .80, value, color="#c9d4d8", lw=1.2)
        ranks.scatter(value, y, s=19, color=color, zorder=3)
    ranks.hlines(1, values[1], stats["dir_med"], color=TEAL, lw=1.1)
    ranks.scatter(stats["dir_med"], 1, s=21, fc="white", ec=TEAL, lw=1.05, zorder=4)
    ranks.set(xlim=(.80, 1.01), xticks=[.80, .90, 1.00], yticks=range(len(labels)), yticklabels=labels,
              ylim=(4.55, -.55))
    style(ranks, "x")
    ranks.tick_params(labelsize=8.4)
    fig.text(.96,.948,"Weight draws: ● minimum   ○ median",ha="right",fontsize=8,color=MUTE)

    cases = ("closed", "x474", "x474_plus_3", "x474_plus_6_3")
    chosen = {(r["plan"], int(r["C_preposition"])): 100*float(r["top10_coverage"])
              for r in records("a5_restoration_stock_v1")
              if r["AB_state"] == "A_cut" and r["scenario"] == "central" and r["C_preposition"] in ("0", "67")}
    np.testing.assert_allclose([chosen[p, 0] for p in cases], [0,5.48,12.74,12.74], atol=.005)
    np.testing.assert_allclose([chosen[p,67] for p in cases], [3.41,8.89,14.47,14.47], atol=.005)
    np.testing.assert_allclose([chosen[cases[2], dose] for dose in (0,67)],
                               [chosen[cases[3], dose] for dose in (0,67)], atol=1e-8, rtol=0)
    for y, case in enumerate(cases[:3]):
        a, b = chosen[case,0], chosen[case,67]
        road.hlines(y,a,b,color="#9db3bd",lw=1.45)
        road.scatter(a,y,s=33,fc="white",ec=BLUE,lw=1.15,zorder=3)
        road.scatter(b,y,s=33,color=TEAL,zorder=3)
        for point, offset, color in ((a,-.21 if a else 0,BLUE),(b,.21,TEAL)):
            road.text(point+offset,y-.26,f"{point:.2f}",ha="center",va="bottom",
                      fontsize=9.2,weight="bold",color=color)
    road.set(xlim=(-.55,16.2), xticks=[0,4,8,12,16], yticks=range(3),
             yticklabels=["Roads closed","X474 only","Five or seven links"],
             ylim=(2.48,-.90), xlabel="Central-scenario top-ten coverage (%)")
    style(road,"x")
    road.tick_params(labelsize=9)
    road.xaxis.label.set_size(9.2)
    for label in road.get_yticklabels():
        label.set_fontweight("semibold")
    fig.text(.275,.447,"○  250 rations each at A and B",fontsize=8.7,color=BLUE,weight="bold")
    fig.text(.700,.447,"●  67 rations at C",fontsize=8.7,color=TEAL,weight="bold")
    save(fig, "sensitivity_comparison.pdf")


def detailed_comparison(stats):
    fig = plt.figure(figsize=(WIDTH, 2.72), facecolor="white")
    rank = fig.add_axes([.078,.15,.375,.72])
    gap = fig.add_axes([.635,.55,.345,.31])
    top = fig.add_axes([.635,.15,.345,.31])
    fig.text(.012,.952,"A   Removing one indicator",fontsize=9,weight="bold")
    fig.text(.53,.952,"B   Releasable stock at C",fontsize=9,weight="bold")
    colors = {"H": BLUE, "E": ORANGE, "C": TEAL}
    indicators = sorted(stats["drops"], key=stats["drops"].get)
    loss = [1-stats["drops"][name] for name in indicators]
    rank.barh(indicators,loss,color=[colors[name[0]] for name in indicators],height=.62)
    rank.set(xlabel="Loss in Spearman correlation",xlim=(0,.056),xticks=[0,.025,.05])
    rank.invert_yaxis()
    style(rank,"x")

    rows = [r for r in records("a5_expanded_partial_c_v1") if r["AB_state"] in ("A_cut","B_cut")]
    fallback = [r for r in rows if r["mode"] == "early_AB"]
    baseline = max(float(r["gap"]) for r in fallback)
    baseline_top = min(100*float(r["top10_coverage"]) for r in fallback)
    assert len(fallback) == 12
    quantities = np.arange(135)
    gaps, coverage = [], []
    for number in quantities:
        cases = [r for r in rows if r["mode"]=="partial" and r["C_planned"]=="134"
                 and int(r["C_releasable"])==number]
        assert len(cases)==12
        gaps.append(max(float(r["gap"]) for r in cases)-baseline)
        coverage.append(min(100*float(r["top10_coverage"]) for r in cases))
    meets = [q for q in quantities if gaps[q]<=1e-6 and coverage[q]>=baseline_top-1e-6]
    assert min(meets)==67
    for ax, values, base, color, label in (
        (gap,gaps,0,ORANGE,"Extra gap (rations)"),
        (top,coverage,baseline_top,TEAL,"Min. top-ten (%)"),
    ):
        ax.plot(quantities,values,color=color,lw=1.35)
        ax.axhline(base,color=MUTE,ls=(0,(3,2)),lw=.75)
        ax.axvline(67,color="#81949e",ls=":",lw=1)
        ax.scatter(67,values[67],s=17,color=color,zorder=4)
        ax.set(xlim=(0,134),xticks=[0,33,67,100,134],ylabel=label)
        style(ax,"y")
    gap.tick_params(labelbottom=False)
    top.set_xlabel("Rations releasable at C")
    save(fig,"sensitivity_diagnostics.pdf")


if __name__ == "__main__":
    q4 = "q4_team_13_v1"
    audit = archive(q4,"handoff_audit.json")
    stats = archive(q4,"model13_stats.json")
    main_comparison(audit,stats)
    detailed_comparison(stats)
