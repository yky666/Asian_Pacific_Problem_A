# Problem A | Reproducibility package

Team apmcm26307344. This package contains code, configurations, archived numerical evidence, derived masks, manuscript source, figure inputs and the AI disclosure. The submission PDF and signed Control Sheet are separate submission items.

## Problem 1 | Primary CNN and comparison methods

The [CNN run](../runs/a1_candidate_A_cnn_band4_v1/summary.json) uses the four original optical bands and one post-event SAR channel. NIR is the working interpretation of the fourth channel; the TIFF declares it as alpha. The 97.1% intermediate-value fraction comes from the archived full-attachment audit. The autocorrelation and water/land means are team sample diagnostics reported in Q1_en.tex within the team archive Q1_LaTeX.zip. The channel ablation uses the stored digital numbers. The RF comparison uses RGB and SAR features, with the TIFF alpha-derived mask used for optical validity.

The published run directory contains the split and model fingerprints, threshold sweep, training history and per-tile area and pixel metrics. The CNN, RF and Lee results share the same candidate-A spatial split. The two model runs also share the evaluation mask on all 300 validation and held-out images.

### Refit the CNN

The commands below use a CPU Python with Rasterio, NumPy, SciPy, scikit-learn, joblib, pyproj and Shapely, and a CUDA Python with NumPy and PyTorch 2.6.0+cu124. The recorded CUDA run used an RTX 4090. From the repository root, set the two interpreters and use the official Attachment 1 TAR and its extracted dataset directory. The audit and split generators take fresh output directories.

```sh
cpu=python
gpu=/path/to/cuda/python
audit=data/meta/attachment1_audit_v1
splits=data/meta/a1_preparation_v1
split="$splits/candidate_A_within_regions.csv"
rf=runs/a1_candidate_A_corrected_rf_v1
run=runs/a1_candidate_A_cnn_band4_reproduction

"$cpu" src/quality_checks/audit_attachment.py /path/to/attachment1.tar \
  "/path/to/Attachment 1 Model Training Dataset" "$audit"
"$cpu" src/quality_checks/propose_a1_splits.py "$audit/manifest.csv" \
  "$audit/raster_metadata.jsonl" configs/data/a1_candidate_review.json "$splits"
"$cpu" src/a1/replay_team_rf.py "$audit" "$split" "$rf" --jobs 6

code=src/a1/train_cnn_band4.py
"$cpu" "$code" prepare "$run"
"$gpu" "$code" fit "$run"
"$cpu" "$code" validate "$run"
"$cpu" "$code" prepare-test "$run"
"$gpu" "$code" test "$run"
"$cpu" "$code" report "$run"
```

An existing matching audit, split or RF archive can be reused in its prescribed location. The RF replay generates its own model and outputs as well as the Lee comparison. The CNN freezes the threshold using validation area MAE before loading the test rasters. See `summary.json` and `test_per_tile_metrics.csv` for the held-out evaluation. The original RF archive can be checked independently with `src/quality_checks/verify_a1_archived_predictions.py`.

### Repeat the matched input comparisons

The RF cutoff group comparison uses `runs/a2_grouped_comparison_v1/group_tradeoff.csv`.
Recompute it from the packaged `validation_cases.csv` and `per_tile.csv`
identified in that folder's `scope.json`: fix the two ten-tile groups at
cutoff 0.50, separate the overlap, then sum FP and FN areas at 0.50 and 0.65.

In the CNN sequence above, use `runs/a1_candidate_A_cnn_rgb_sar_v1` as the output and add `--drop-band4` to the `prepare` command. The later stages inherit the setting from the run configuration. For the RF band-4 comparison, run the RF replay with output `runs/a1_candidate_A_rf_band4_v1` and add `--include-band4`. Refit the full CNN to `runs/a1_candidate_A_cnn_band4_v1` in a fresh experiment workspace for comparison with the archived CNN.

    python src/a1/compare_band4_runs.py runs data/meta/attachment1_audit_v1/manifest.csv runs/a1_band4_comparison_replay

The script checks the four valid masks and pooled metrics and renders the two held-out examples.

### Repeat the Hengzhou evidence and priority check

From the [Zenodo v2 deposit](https://zenodo.org/records/21403922), use the two `regional_flood_evidence_2026-07-0{6,7}.tif` files, their `valid_observation_support_2026-07-0{6,7}.tif` companions and `MANIFEST_SHA256.csv`. Place these five files in the same directory. The 6 July product uses LT-1B and the 7 July product independently processes the same GF3B acquisition as A3.

```sh
python src/data/compare_hengzhou_evidence.py \
  runs/a3_hengzhou_water_balance_v1 /path/to/derived-zenodo-files \
  runs/a4_hengzhou_inputs_v2 \
  data/processed/gis/chn_pop_2025_CN_100m_R2025A_v1_city_search_box.tif \
  runs/a3_a4_hengzhou_evidence_replay
```

The script checks the source hashes, compares regional flood evidence on valid overlap, reapplies the A4 exposure and scoring rules, and exports the paired grid ranks. The [reported summary](../runs/a3_a4_hengzhou_evidence_v1/summary.json) specifies the observed dates and the limits of the comparison.

### Verify A1 and A2 holdout support

Run with the original Attachment 1 tar, Rasterio and NumPy:

    python src/quality_checks/audit_a1_a2_holdout_support.py "/path/to/Attachment 1 Model Training Dataset.tar" runs/a2_team_per_class_rf_reference_v1/split.csv runs/a1_candidate_A_cnn_band4_v1/test_per_tile_metrics.csv runs/a1_a2_holdout_support_v1/summary.json

The check verifies the original tar hash and rebuilds the two raster masks for all 164 tile IDs. The A1 rows in the A1?A2 comparison use the test metrics in runs/a1_band4_comparison_v1/summary.json. The archived P1 aggregates are in paper/p1_rows.tex. A paired score comparison also requires the per-tile P1 predictions or metric files.

### Check the same-day DP-15 published overlay

Download [Shan et al. Figure 5](https://mdpi-res.com/remotesensing/remotesensing-18-04011/article_deploy/html/images/remotesensing-18-04011-g005.png) as `shan_figure5.png`. Use the SCL asset of [S2B_49QCF_20260708_0_L2A](https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/S2B_49QCF_20260708_0_L2A). The archived check reads the 20 m asset window at column 610 and row 2544, width 1093 and height 1014, with zero-based offsets, and retains the window CRS and transform in `s2_20260708_aoi_scl.tif`. The A3 footprint is in WGS84/UTM 49N. Its SCL values are 8 and 9, medium- and high-probability cloud.

From the repository root with Rasterio, NumPy and Pillow installed, run:

    python src/quality_checks/audit_a3_independent_evidence.py /path/to/shan_figure5.png /path/to/s2_20260708_aoi_scl.tif runs/a3_hengzhou_expanded_v1/expanded_masks.tif runs/a4_hengzhou_expanded_inputs_v1/roads_source.geojson runs/a3_a4_hengzhou_evidence_v1/independent_20260707.json

The JSON records the input hashes, highway placement check and all nine translations. The visible printed DP-15 evidence supports coarse positive co-location on 1 km grids.

## Verify the archived experiment chain

Run the following command from the project root to reproduce the
study architecture, the P1 network and the A3 core/added area comparison.
The architecture uses the A1 band-4 comparison, paired A2 holdout
errors, A3 expanded scenario summary, Q4 central ranking, and the A5
expanded dispatch report. The mini-panels are drawn directly as vector
graphics. The figure uses the template's 146.4 mm A4 text block.

    python src/quality_checks/plot_paper_review_figures.py


Extract the ZIP while preserving directories. Use Python 3.12 with NumPy 1.26.4 and Rasterio 1.4.4. For figure regeneration also install Matplotlib. From the package root run:

    python src/quality_checks/audit_submission_chain.py . --output audit_recomputed.json --write-tex

The audit checks the split fingerprint and A1 tile sums, P1 checkpoint lineage, four P1 input settings, three 7 July radar bands, raster area balances, 1 km exposure summaries, 93 stock cases and 6,603 grid dispatch records. The stored paper/numeric_audit.json records input hashes. Package checksums are in SHA256SUMS.txt.

From paper/, run xelatex -interaction=nonstopmode -halt-on-error main.tex twice. The figure files are provided. The plotting entry is src/quality_checks/plot_paper_evidence.py. The original team ZIP is retained in the internal project, and the original illustrative figure used in the paper is supplied directly.

To recreate the two submission figures for the paired A2 error distribution and central/broad A5 route examples, run python src/quality_checks/plot_submission_decisions.py. The paired test tables, projected raster mask, OSM road graph and route GeoJSON are provided.

To recreate the A3--A4 rescue overlay, run python src/quality_checks/plot_flood_rescue_overlay.py. It verifies the rendered road-intersection lengths against the exposure summaries, then places the three consensus masks, archived OSM road geometry and ranked 1 km grids on common UTM axes.
The same command recreates the equal-scale D--F detail panels and the cross-scenario rank and road comparison. The windows are coordinate-based selections from the published grid and exposure archive.

Run python src/quality_checks/plot_stock_tradeoff.py to redraw the broad-scenario prepositioning comparison from the archived stock sweep.

Run python src/quality_checks/plot_a3_expanded_coverage.py to verify the wider A3 mask counts and regenerate the coverage map. The archived `coverage.json` records separate peripheral and combined areas plus the source fingerprints. To rebuild the wider masks, `src/data/extend_a3_radar_support.py earlier --help` documents the original calibrated Sentinel-1D, DEM and archived calibration inputs used to produce `a3_earlier_layers.tif`. Its `replay --help` documents the repeat with the supplied early layers, the original core grid and both original 7 July L2 scenes. Replay uses the frozen core thresholds.

Run `python src/quality_checks/plot_a3_terrain.py` from the extracted ZIP root to regenerate the A3 terrain overlay in PNG and PDF. The bundled 90 m display elevation and HydroRIVERS subset are archived in `runs/a3_terrain_display_v1` alongside source hashes and processing metadata. To rebuild those display inputs from the local Copernicus DSM and HydroRIVERS archive, install `pyshp` and run the same command with `--prepare`. The terrain view uses eightfold vertical exaggeration. Flood areas are calculated from the original 10 m masks. The northern strip beyond the local elevation tile is shown in plan view with the original radar coverage state. Produced using Copernicus WorldDEM-30 © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018 provided under COPERNICUS by the European Union and ESA, all rights reserved. River network source is HydroRIVERS v1.0 (Lehner and Grill, 2013, DOI `10.1002/hyp.9740`).

## Wider A4–A5 comparison

For the printed X579 and X474 insets, run
`python src/quality_checks/plot_flood_rescue_overlay.py`. The figure
uses the core masks and core dispatch ranks. The named-road overlap
values and dated field evidence are in
`docs/source_notes/a3_a5_external_evidence_followup_2026-11-28.md`.
The wider scenario maps use the expanded footprint and Q4 ranks.
The letter's action diagram is set directly in
`paper/recommendation_letter.tex` from the three recommendations.

Run `python src/quality_checks/plot_a4_a5_summary.py` to reproduce the
printed PDF exposure map and an independent dispatch flow, along with their PNG previews. The map reads the three
Q4 population tables, the scenario road intersections and radar support
bands, and the archived mapped roads. It replays the team's frozen
13-indicator sensitivity calculation in a temporary folder for the
grid-level ranks and checks the central top ten and scenario overlaps
against the archived Q4 results. The flow figure reads
the expanded original-entrance plan with the same 500 rations under
strict, central and broad wet-road closures. It checks entrance stock
use, deliveries, gaps and the scenario-specific top ten
against the archived dispatch tables. The manuscript uses the team-supplied
vector layout in [a5_west_stock_dispatch.pdf](figures/a5_west_stock_dispatch.pdf).
Its values come from the current-plan wet-closure rows of
[report.json](../runs/a5_expanded_plans_v1/report.json).
The earlier DSI grade map and example route map are also included.

From the package root, with NumPy, SciPy, Rasterio, Shapely, PyProj and Matplotlib installed, run:

    python src/quality_checks/audit_expanded_hengzhou_dispatch.py .
    python src/quality_checks/plot_expanded_hengzhou_priorities.py
    python src/quality_checks/write_expanded_hengzhou_tables.py

The audit solves the two expanded travel-rule cases from the archived origin–destination times. The same fixed 284/216-ration stock is used for all dispatch comparisons. The core reference and original prepositioning analysis are archived separately.

To recompute the GIS overlays, run `src/data/prepare_expanded_hengzhou_exposure.py` with the expanded masks and Guangxi OSM PBF. Run `src/data/compute_a4_exposure.py --help` to specify the 100 m WorldPop raster and each pair of `<scenario>_valid` and `<scenario>_new` bands. Use `--partition-population` for the aligned expanded grid. The option checks population totals on an independent 3 km partition. Run `src/data/score_a4_scenario_stability.py` on those outputs, followed by `src/data/replay_expanded_hengzhou_dispatch.py` to rebuild the travel and assignment records using the raw site-audit DEM and WorldCover rasters. The scripts take the input paths documented by their command-line help.

The supplementary per-class RF archive under `runs/a2_team_per_class_rf_reference_v1/` records the upstream commit, split, thresholds, metrics and tile records. It uses the external WorldCover map and is included as an A2 comparison.

Run `python src/data/compare_expanded_a5_plans.py . <fresh-run-directory>` to reproduce the western cut diagnostics, screen the eastern site and solve all three 500-ration plans on the expanded footprint. The packaged input graph, A4 ranks, scenario raster and settings suffice. Run `python src/quality_checks/render_expanded_a5_plans.py` to replay the six plan/network combinations from the archived OD table and recreate the map and LaTeX rows. The unknown-road stress applies each plan's original stock vector.

Run `python src/quality_checks/plot_a3_scope_change.py` to check that original and added areas sum to the expanded totals for each scenario and recreate the two-panel A3 comparison.

Run `python src/data/sweep_expanded_a5_preposition.py . <fresh-run-directory>` to solve the eastern 0–150 ration sweep, including early southeast fallback, four trapped shares and both travel graphs. All inputs are packaged. Run `python src/quality_checks/plot_expanded_a5_sweep.py` to reconcile the archived scenario totals with all 48,988 dispatch rows and regenerate the figure. To reproduce the spatial overlay of original and added coverage, run `python src/quality_checks/plot_a3_expanded_coverage.py`.

The P1 architecture diagram is drawn by src/quality_checks/plot_p1_architecture.py from the implemented architecture in src/a2/research_torch.py.

## Where the data enter

- A1 uses official Attachment 1. The CNN and RF replays are documented above. The archived A1–A2 chain uses the original RF benchmark.
- A2 uses the recorded spatial split and configs/experiments/a2_research_v1.json. The GEOID comparison manifest identifies the public dataset revision, fixed cohorts and the fitted control. The original runs/a2_ai_research_v1 threshold and replay reports identify the separate P1 checkpoint. A full fit needs the source rasters and the documented CUDA/PyTorch runtime.
- A3 ships the derived water-balance masks and the P1 paired masks, both in UTM 49N. Reprocessing from source needs the original GF3B, AIRSAT-05, Sentinel-1D and Sentinel-2 products, SNAP 14 and ancillary files.
- A4 uses the three named consensus valid and new raster bands, WorldPop 100 m estimates and OSM geometry. Full GIS replay needs the WorldPop and OSM source data.
- A5 ships the directed graph, scenario settings, route examples, demand and stock comparisons. Full optimization also needs the DEM and WorldCover layers used in the route audit.

The official competition input and raw external source downloads remain available through the competition, providers or original project archive. The packaged audit checks the published tables directly from the derived evidence.

Replay the A5 entrance and last-mile stress with python src/data/stress_expanded_a5_access.py . <fresh-run-directory>. The run crosses five stock placements, four access states, two road rules and three flood scenarios. Run python src/quality_checks/plot_expanded_a5_access.py against the archived output to reconcile all 120 summaries against 26,480 grid dispatch rows and regenerate the figure. Input hashes, stock placements and removed origins are recorded in the run's summary.

Run python src/data/screen_a5_backup_hubs.py . <fresh-run-directory> to screen the independent backup pair and solve the three fixed-stock portfolios. Run python src/quality_checks/plot_a5_backup_hub_routes.py to reconcile shipment, grid and scenario totals and redraw the route map. The archive includes the candidate screen, input hashes, road routes and conceptual connectors in routes.geojson, dispatch amounts and transport times.

Run python src/data/stress_a5_single_backup.py . <fresh-run-directory> to replay the 189 A5 single-backup cases and the directed feeder audits. Use python src/quality_checks/plot_a5_single_backup.py to reconcile the archived grid totals and redraw both figures. The storage inventory can be recreated from the project input guangxi-260101.osm.pbf with python src/data/audit_a5_backup_storage.py <pbf> runs/a5_expanded_backup_hubs_v1/sites.csv <output.json>. The archive includes the resulting inventory, source hash, public evidence and feeder route GeoJSON.

Run python src/data/stress_a5_third_backup.py . <fresh-run-directory> for the third-hub screen, single-hub comparisons, alternative connectors and conditional X474 route. Run python src/quality_checks/plot_a5_third_backup.py for numeric verification and the two-panel route map. Run python src/quality_checks/audit_a4_core_indicators.py . <fresh-run-directory> for the explicit extent/intensity score sensitivity.

Run python src/data/sweep_a5_x474_c_stock.py . <fresh-run-directory> to replay the 900 fixed-stock cases and C ingress checks. Run python src/quality_checks/plot_a5_x474_c_sweep.py against the archived outputs to reconcile deliveries and draw the dose plot. Use the storage-audit script with the same source PBF and the packaged C_site.csv to recreate the C neighborhood inventory.

Run python src/data/sweep_a5_partial_c_receipt.py . <fresh-run-directory> for the exact integer releasable-stock thresholds and custody examples. Run python src/quality_checks/plot_a5_partial_c.py to redraw the decision figure. Scenario-level deliveries are checked against grid totals inside the replay. Thresholds compare the same road and A/B states.

Run python src/data/replay_a5_adaptive_c.py . <fresh-run-directory> to replay 3,024 capacity-based allocation cases. The exact scenarios and input fingerprints are packaged.

Run python src/data/replay_a5_road_restoration.py . <fresh-run-directory> to replay the 81 restoration comparisons. Run python src/quality_checks/plot_a5_road_restoration.py to regenerate the figure. The archive includes the exact candidate endpoints and grid dispatch results.

Run python src/data/replay_a5_restoration_stock.py . <fresh-run-directory> for 216 crossed road and stock cases. Run python src/quality_checks/plot_a5_restoration_stock.py to reproduce the figure from the archived runs. The facility candidate extractor takes the archived Guangxi PBF as an external input and produces the packaged candidate CSV and GeoJSON. Its fingerprint is in the facility summary.

Run python src/data/replay_a5_extra_segments.py . <fresh-run-directory> for the 2,340 stock and restoration scenarios, including 585 five-versus-seven pairs and new grid allocations. Run python src/quality_checks/plot_a5_extra_segments.py for the figure.

Run python src/data/replay_a5_grid6_floor.py . <fresh-run-directory> to reproduce the grid minimum and displaced allocations. Run python src/quality_checks/plot_a5_grid6_floor.py to reproduce the archived figure.

### Grid 331_2533 dry handoff

Run `python src/data/replay_a5_dry_handoff.py . <fresh-run-directory>` and compare each result with `runs/a5_grid6_handoff_v2/`. The GeoJSON contains modeled road traces and screened connectors. To render the archived map and coverage comparison, run `python src/quality_checks/plot_a5_dry_handoff.py`. The assumptions and date-specific public evidence are recorded in `docs/source_notes/a5_grid6_handoff_2026-11-29.md`.

### Grid 331_2533 independent land and boat handoffs

Run `python src/data/replay_a5_grid6_boat.py . <fresh-run-directory>`. Compare the CSV, GeoJSON and JSON files with `runs/a5_grid6_boat_v2`. Plot from the archive with `python src/quality_checks/plot_a5_grid6_boat.py`. The matched dry comparator uses the prior audited handoff CSV. The note at `docs/source_notes/a5_grid6_boat_2026-11-29.md` gives the assumptions and field source scope.

### Grid 331_2533 air transfer and compound stress

Run `python src/data/replay_a5_grid6_uav.py . <fresh-run-directory>`. Compare with `runs/a5_grid6_uav_v1`. The aligned WorldCover excerpt and input provenance are under `runs/a5_uav_inputs_v1`. Rebuild the figure with `python src/quality_checks/plot_a5_grid6_uav.py`. The source note documents the closure scope, field evidence and Q4 interface audit.

### Final 13-indicator Q4 and the fixed A5 interface

The manuscript integrates the team's newer Q4 write-up and four
original figures. Their hashes and the population and rank crosswalk
are recorded in `docs/source_notes/q4_team_revision_2026-11-29.md`.
The final grid scores and sensitivity results can be checked using
the workflow below. The letter is compiled as part of A5.

Run `python src/quality_checks/audit_q4_handoff.py` and compare its JSON with `runs/q4_team_13_v1/handoff_audit.json`. The audit checks input hashes, reruns the delivered DSI and sensitivity code with portable paths, and joins the frozen A5 inputs by physical unit ID. Run `python src/quality_checks/plot_q4_delivery.py` for the grade atlas and main-text sensitivity figure. The package preserves the team file manifest and source tables. Upstream Q4 population and facility preprocessing starts from team local inputs; the supplied intermediate tables reproduce the published grades and verified sensitivity tests. The final central scenario replay uses the delivered version-3 central table. The delivered earlier scenario JSON is retained in the archive.

Detailed figures removed from the print layout remain in this archive with their original run outputs. The final A5 scenarios and recomputation scripts are the same as in the prior revision.

Run `python src/quality_checks/plot_spatial_tradeoffs.py` to generate the Q4 DSI prism view and A5 prepositioning matrix from archived Q4 scores and A5 dispatch results. No model or inputs are changed.

The manuscript embeds vector PDF exports for the diagrams, charts, and
thematic maps. A3 and A4 categorical maps draw native mask boundaries
as polygons in projected coordinates. The terrain surface is vector
geometry from the display DEM. The original A1 sensor-image panel
retains its source pixels. The reference-link and source checks are in
[REFERENCE_AUDIT.md](REFERENCE_AUDIT.md).

Run `python src/quality_checks/plot_sensitivity_comparison.py` to render the model-evaluation and appendix sensitivity panels from the frozen Q4 rankings, road reopening cases and partial stock release records. The script verifies the printed road comparison and the 67-ration threshold.

The Grade IV dot grids, stock-disposition arrows, and direct road-comparison labels incorporate layout ideas from the team's revised figure proof. The panels are regenerated from the same archived results with the paper's plotting scripts.

Run `python src/quality_checks/plot_supplementary_sensitivity.py` to rebuild the four distribution and trade-off figures. It uses the paired 164-tile comparison, replays the archived Q4 ranking and its 50 Dirichlet draws, and computes the conditional Pareto frontier directly from the prepositioning sweep.
