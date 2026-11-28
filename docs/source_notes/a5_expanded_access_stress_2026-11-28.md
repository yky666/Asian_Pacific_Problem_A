# Expanded A5 entrance and last-mile stress | 2026-11-28

The run reuses the expanded OD matrices and grid demand from the archived A5 plans. The demand is a model estimate on supported cells. The 45-minute route limit, 800-metre final connector limit and unknown-edge closure rule are unchanged. Input SHA-256 fingerprints are in the archived summary.

The simulated outages remove all outgoing arcs from the southeast entrance, the eastern temporary point after receipt, or both. These removals are stress assumptions. They describe the consequence of losing modeled access. The 50-ration reserve is a tested assumption (10% of total stock). The primary reserve splits 25 west and 25 north. Separate cases place all 50 west or all 50 north. East prepositioning assumes that 150 rations have already arrived. Committed stock remains at its site when the outgoing arcs are removed.

The worst gap is the largest unmet demand across the three floods for a given stock plan, road rule and outage state. Top-ten coverage is the ration share supplied to the fixed ten A4 priority grids for each flood. Fractional values are ration equivalents from the allocation model.

Confirm southeast routes before using that entrance as the fallback. If it fails, release stock from a site with confirmed independent onward access. If both fail, account for inaccessible stock and the remaining grid demand, and seek independently routed supply for uncovered demand. This supply is outside the fixed 500-ration replay.
