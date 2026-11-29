# A5 conditional route restoration and data inventory

Physical stock is 500 rations, initially 250 each at A and B. A failed hub retains its inaccessible stock. The road graph retains the two original hub outages, the unknown-road closure rule, the directed road restrictions and the 45-minute/800-m limits. The baseline explicitly closes the nominated X474 segment even under the strict flood, where it has no sampled wet hits. The other candidate sets come from previously archived paths that minimize the number of reopenings from B to central priority ranks 1, 6 and 3 under A failure. Their combinations are conditionally made passable without reducing the original impaired travel weights. Mandatory site cuts remain closed. The number of selected segments is a count of modeled graph edges, not a crew or time budget. This is not an excavation or repair sequence.

The X474 corridor notice dated July 10 and the Yunbiao clearance account published July 13 apply at corridor scale. The exact 183 m segment and the other candidate edges have no verified vehicle access record at 18:50 on July 7. The counts and delivery gains are counterfactual. Reachable demand measures supported ration equivalents connected to at least one stocked, usable hub; delivery is the quantity assigned after stock and grid constraints.

- [Traffic notice](https://finance.sina.cn/2026-07-11/detail-inihmeqy6623713.d.html)
- [Clearance account](https://nnxczxjt.com/portal/article/index.html?cid=1&id=284&mid=)

## Data inventory checked on sys01

Project root: /mnt/data/yangky/Asian_Pacific_problemA

- data/raw/gis/guangxi-260101.osm.pbf (45,883,812 bytes). The modeled route graph is already derived from the project OSM data. Public replacement source: https://download.geofabrik.de/asia/china/guangxi.html. OSM attribution and ODbL apply: https://www.openstreetmap.org/copyright.
- data/raw/statistics/chn_pop_2025_CN_100m_R2025A_v1.tif (922,251,437 bytes), with the city crop data/processed/gis/chn_pop_2025_CN_100m_R2025A_v1_city_search_box.tif. Public source and product license: https://stac.worldpop.org/collections/CHN/items/chn_pop_2025_CN_100m_R2025A_v1. WorldPop is estimated population, not a disaster-day headcount. The existing A4 supported estimate remains frozen for this comparison.
- data/processed/a2_environment_v1/Copernicus_DSM_COG_10_N22_00_E109_00_SLOPE.tif (42,593,242 bytes) and matching DSM source tile. Public Copernicus GLO-30 DSM and license: https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM. The slope is terrain evidence and is not used to infer repair hours or observed passage.
- The teammate's exact shapefile set and the named 959-row facilities CSV were not located in the project search. The archived facility_candidates.geojson contains no features. A public OSM facility search can generate a new inventory, with its own completeness and coordinate audit, rather than reproduce that table or establish event-time operating capacity.

The existing N22 slope tile ends at 23.000139 N and covers the southern part of the analysis. We derived the complementary northern slope tile on sys01 using the existing slope_file routine and the already archived N23 DSM. New file: data/processed/a2_environment_v1/Copernicus_DSM_COG_10_N23_00_E109_00_SLOPE.tif. SHA-256: b6a692eb8f5384a726b6da79e75f668103b5c77b2d1c864371d68905dc335923. Both slope layers use EPSG:4326 and 1 arc-second spacing. Their bounds are contiguous and jointly cover the 22.86 to 23.04 N window. Produced using Copernicus WorldDEM-30 (c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.
