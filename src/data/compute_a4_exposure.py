"""Overlay A3 scenarios with native population count cells and the existing OSM roads."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import shapes
from shapely import STRtree, transform, union_all
from shapely.geometry import shape

from prepare_hengzhou_exposure_inputs import allocate_population, project, write_geojson


def mask_geometry(mask, affine):
    return union_all([shape(geometry) for geometry, _ in shapes(mask.astype("uint8"), mask=mask, transform=affine)])


def features(path):
    converter = project("EPSG:4326", "EPSG:32649")
    return [(transform(shape(f["geometry"]), converter, interleaved=False), f["properties"])
            for f in json.loads(path.read_bytes())["features"]]


def run(scenario, bands, source, population, out):
    out.mkdir(parents=True, exist_ok=False)
    with rasterio.open(scenario) as src:
        if src.crs.to_epsg() != 32649:
            raise ValueError("Expected the A3 metric grid")
        valid_band, flood_band = (src.read(src.descriptions.index(name)+1) == 1 for name in bands)
        if np.any(flood_band & ~valid_band):
            raise ValueError("Flood outside the reported valid observations")
        valid = mask_geometry(valid_band, src.transform)
        flood = mask_geometry(flood_band, src.transform)
    area, = [geometry for geometry, _ in features(source/"aoi_candidate.geojson")]
    roads = features(source/"roads_source.geojson")
    road_geoms = [g for g,_ in roads]
    index = STRtree(road_geoms)
    backward = project("EPSG:32649","EPSG:4326")
    flags = []
    for geometry, metadata in roads:
        wet = geometry.intersection(flood)
        if wet.length:
            flags.append((transform(wet, backward, interleaved=False),
                          {**metadata, "potentially_exposed_m":wet.length}))
    write_geojson(out/"road_intersections.geojson",flags)
    population_total = {}
    flood = flood.intersection(area)
    valid = valid.intersection(area)
    for size in (1000,2000):
        units = [(p["unit_id"],geometry) for geometry,p in features(source/f"risk_units_{size}m.geojson")]
        wet_units = [(name,geometry.intersection(flood)) for name,geometry in units]
        covered = [(name,geometry.intersection(valid)) for name,geometry in units]
        wet_pop, direct_pop = allocate_population(population,flood,wet_units)
        covered_pop,_ = allocate_population(population,valid,covered)
        rows = []
        for i, ((name,geom), (_,wet), (_,common)) in enumerate(zip(units,wet_units,covered,strict=True)):
            pop,support = wet_pop[i]
            def road_length(region):
                return sum(region.intersection(road_geoms[j]).length for j in index.query(region,predicate="intersects"))
            rows.append({"unit_id":name,"unit_area_m2":geom.area,"valid_area_m2":common.area,
                         "flood_area_m2":wet.area,"unknown_area_m2":max(0,geom.area-common.area),
                         "population_support_over_flood_m2":support,
                         "population_support_over_valid_m2":covered_pop[i,1],
                         "exposed_population_on_supported_cells_est":float(pop) if support else (0 if wet.is_empty else None),
                         "road_on_valid_m":road_length(common),"potentially_exposed_road_m":road_length(wet)})
        with (out/f"exposure_{size}m.csv").open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        if abs(sum(row["flood_area_m2"] for row in rows)-flood.area) > .001:
            raise ValueError("Flood area does not reconcile across evaluation units")
        population_total[str(size)] = {"units":len(units), "people_est_on_supported_flood":direct_pop,
            "flood_area_with_population_support_m2":float(wet_pop[:,1].sum()),
            "valid_area_with_population_support_m2":float(covered_pop[:,1].sum()),
            "flood_area_without_population_support_m2":max(0.0,float(flood.area-wet_pop[:,1].sum())),
            "roads_potentially_exposed_m":sum(row["potentially_exposed_road_m"] for row in rows)}
    summary={"scenario":str(scenario),"valid_band":bands[0],"flood_band":bands[1],
             "worldpop":str(population),"valid_area_km2":valid.area/1e6,
             "flood_area_km2":flood.area/1e6,"aoi_km2":area.area/1e6,
             "roads_total_m":sum(g.length for g,_ in roads),
             "roads_potentially_exposed_m":sum(g.intersection(flood).length for g,_ in roads),
             "roads_on_valid_m":sum(g.intersection(valid).length for g,_ in roads),
             "roads_on_unknown_m":sum(g.difference(valid).length for g,_ in roads),
             "bridge_roads_potentially_exposed_m":sum(g.intersection(flood).length for g,p in roads if p.get("bridge") not in (None,"no")),
             "scale_checks":population_total}
    for stats in population_total.values():
        if abs(stats["roads_potentially_exposed_m"]-summary["roads_potentially_exposed_m"]) > .02:
            raise ValueError("Road length does not reconcile across evaluation units")
    (out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("scenario","source","population","out"):
        p.add_argument(key,type=Path)
    p.add_argument("--bands",nargs=2,required=True)
    run(**vars(p.parse_args()))
