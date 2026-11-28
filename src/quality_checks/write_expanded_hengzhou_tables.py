"""Write the manuscript scope comparison from the verified A4/A5 results."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def main():
    run = ROOT/"runs/a4_a5_hengzhou_expanded_v1"
    report = json.loads((run/"scope_comparison.json").read_bytes())
    ranks = json.loads((run/"a4_stability.json").read_bytes())["scales"]["1000"]
    rows = []
    for row in report["comparison"]:
        scope = row["scope"].title()
        case = row["scenario"].title() if scope == "Core" else ""
        rows.append(
            f'{case} & {scope} & {row["supported_people"]:,.1f} & {row["road_flood_km"]:.2f} & '
            f'{100*row["coverage"]:.2f}\\% & {100*row["top10_coverage"]:.2f}\\% & {row["gap"]:,.2f} \\\\'
        )
    (ROOT/"paper/scope_dispatch_rows.tex").write_text("\n".join(rows)+"\n", encoding="utf-8")
    original = [r for r in report["comparison"] if r["scope"]=="core"]
    wider = [r for r in report["comparison"] if r["scope"]=="expanded"]
    shared = [r["top10_shared_between_scopes"] for r in wider]
    critical = max(wider, key=lambda r:r["gap"])
    old_critical = max(original, key=lambda r:r["gap"])
    strict, central, broad = wider
    stress = report["unknown_road_stress"]["worst_gap_rations"]
    text = (
        f'The expanded analysis scores {ranks["scored_units"]} of {ranks["total_units"]} one-kilometre grids. '
        f'The core and expanded top-ten lists share {shared[0]}, {shared[1]} and {shared[2]} grids in the '
        'strict, central and broad cases. '
        f'Expanded deliveries total {strict["delivered"]:,.2f}, {central["delivered"]:,.2f} and '
        f'{broad["delivered"]:,.2f} rations. The worst shortfall rises from {old_critical["gap"]:,.2f} '
        f'to {critical["gap"]:,.2f} rations. Under the unknown-road closure stress the '
        f'expanded worst shortfall is {stress:,.2f} rations. These are partial-support '
        'estimates under the common stock and travel assumptions.\n'
    )
    (ROOT/"paper/scope_dispatch_text.tex").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
