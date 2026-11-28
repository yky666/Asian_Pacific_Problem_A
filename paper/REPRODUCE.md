# Problem A | Reproducibility package

Team apmcm26307344. This package contains code, configurations, archived numerical evidence, derived masks, manuscript source, figure inputs and the AI disclosure. The submission PDF and signed Control Sheet are separate submission items.

## Verify the reported experiment chain

Extract the ZIP while preserving directories. Use Python 3.12 with NumPy 1.26.4 and Rasterio 1.4.4. For figure regeneration also install Matplotlib. From the package root run:

    python src/quality_checks/audit_submission_chain.py . --output audit_recomputed.json --write-tex

The audit checks the split fingerprint and A1 tile sums, P1 checkpoint lineage, four P1 input settings, three 7 July radar bands, raster area balances, 1 km exposure summaries, 93 stock cases and 6,603 grid dispatch records. The stored paper/numeric_audit.json records input hashes. Package checksums are in SHA256SUMS.txt.

From paper/, run xelatex -interaction=nonstopmode -halt-on-error main.tex twice. The figure files are provided. The plotting entry is src/quality_checks/plot_paper_evidence.py. The original team ZIP is retained in the internal project, and the original illustrative figure used in the paper is supplied directly.

To recreate the two submission figures for the paired A2 error distribution and central/broad A5 route examples, run python src/quality_checks/plot_submission_decisions.py. The paired test tables, projected raster mask, OSM road graph and route GeoJSON are provided.

To recreate the A3--A4 rescue overlay, run python src/quality_checks/plot_flood_rescue_overlay.py. It verifies the rendered road-intersection lengths against the exposure summaries, then places the three consensus masks, archived OSM road geometry and ranked 1 km grids on common UTM axes.
The same command recreates the equal-scale D--F detail panels and the cross-scenario rank and road comparison. The windows are coordinate-based selections from the published grid and exposure archive.

Run python src/quality_checks/plot_stock_tradeoff.py to redraw the broad-scenario prepositioning comparison from the archived stock sweep.

The P1 architecture diagram is drawn by src/quality_checks/plot_p1_architecture.py from the implemented architecture in src/a2/research_torch.py.

## Where the data enter

- A1 uses official Attachment 1. The original training replay is src/a1/replay_team_rf.py and the raster-score verification is src/quality_checks/verify_a1_archived_predictions.py. A full rerun needs the official input, matching audit metadata and raster prediction archive.
- A2 uses the recorded spatial split and configs/experiments/a2_research_v1.json. The GEOID comparison manifest identifies the public dataset revision, fixed cohorts and the fitted control. The original runs/a2_ai_research_v1 threshold and replay reports identify the separate P1 checkpoint. A full fit needs the source rasters and the documented CUDA/PyTorch runtime.
- A3 ships the derived water-balance masks and the P1 paired masks, both in UTM 49N. Reprocessing from source needs the original GF3B, AIRSAT-05, Sentinel-1D and Sentinel-2 products, SNAP 14 and ancillary files.
- A4 uses the three named consensus valid and new raster bands, WorldPop 100 m estimates and OSM geometry. Full GIS replay needs the WorldPop and OSM source data.
- A5 ships the directed graph, scenario settings, route examples, demand and stock comparisons. Full optimization also needs the DEM and WorldCover layers used in the route audit.

The official competition input and raw external source downloads remain available through the competition, providers or original project archive. The packaged audit checks the published tables directly from the derived evidence.
