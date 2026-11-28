"""Verify grid dispatch totals and plot the conservative A5 access stress."""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/a5_expanded_access_stress_v1"
KEY = ("network", "outage", "plan", "scenario")
CASES = ("strict", "central", "broad")
PLANS = ("southeast", "mobile", "east")
STATES = ("normal", "southeast_blocked", "east_last_mile", "both")


def read_rows(name):
    with (RUN / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main():
    result = {tuple(row[field] for field in KEY): row for row in read_rows("scenario_results.csv")}
    totals = defaultdict(lambda: np.zeros(4))
    for row in read_rows("dispatch_by_grid.csv"):
        key = tuple(row[field] for field in KEY)
        shipped = float(row["delivered"])
        demand = float(row["supported_demand"])
        assert -1e-6 <= shipped <= demand + 1e-5
        top = row["a4_top10"] == "True"
        totals[key] += (shipped, demand, shipped * top, demand * top)
    assert len(result) == 120 and result.keys() == totals.keys()
    for key, (shipped, demand, top_shipped, top_demand) in totals.items():
        row = result[key]
        np.testing.assert_allclose(
            [shipped, demand, top_shipped, demand - shipped, top_shipped / top_demand],
            [float(row[name]) for name in ("delivered", "demand", "top10_delivered", "gap", "top10_coverage")],
            atol=1e-5, rtol=0,
        )

    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(10.8, 3.25), layout="constrained")
    for ax, case in zip(axes, CASES):
        rows = [[result["unknown_closed", state, plan, case] for plan in PLANS] for state in STATES]
        top = np.array([[100 * float(row["top10_coverage"]) for row in group] for group in rows])
        ax.imshow(top, cmap="Blues", vmin=0, vmax=44, aspect="auto")
        for y, group in enumerate(rows):
            for x, row in enumerate(group):
                color = "white" if top[y, x] > 24 else "#142b3b"
                ax.text(x, y, f"{top[y, x]:.2f}%", color=color, ha="center", va="bottom",
                        fontsize=10, fontweight="bold")
                ax.text(x, y + .08, f'{float(row["gap"]):,.1f}', color=color,
                        ha="center", va="top", fontsize=8)
        ax.set_title(case.capitalize(), fontsize=12, fontweight="bold")
        ax.set_xticks(range(3), ["All SE", "Mobile 50", "East 150"], fontsize=8)
        ax.set_yticks(range(4), ["Both open", "SE blocked", "East last mile cut", "Both blocked"], fontsize=9)
        ax.set_xticks(np.arange(-.5, 3), minor=True)
        ax.set_yticks(np.arange(-.5, 4), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.5)
        ax.tick_params(which="both", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.savefig(ROOT / "paper/figures/a5_expanded_access_stress.png", dpi=260, facecolor="white")
    print("Verified all 120 rows against 26,480 grid dispatch records.")


if __name__ == "__main__":
    main()
