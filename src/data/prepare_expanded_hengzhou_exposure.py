"""Export A4 grid and OSM inputs on the expanded A3 raster domain."""

import argparse
import json
from pathlib import Path

import rasterio
from shapely import transform
from shapely.geometry import box

from compute_a4_exposure import mask_geometry
from prepare_hengzhou_exposure_inputs import fingerprint, grid, project, scan_osm, write_geojson


def run(water, pbf, out):
    with rasterio.open(water) as ds:
        assert ds.crs.to_epsg() == 32649
        domain = ds.read(ds.descriptions.index("domain") + 1) == 1
        region = mask_geometry(domain, ds.transform)
    backward = project("EPSG:32649", "EPSG:4326")
    focus = transform(region, backward, interleaved=False)
    roads, facilities = scan_osm(pbf, box(*focus.bounds))
    roads = [(cut, props) for geom, props in roads if (cut := geom.intersection(focus)).length > 0]
    out.mkdir(parents=True, exist_ok=False)
    write_geojson(out / "aoi_candidate.geojson", [(focus, {"unit_id": "hengzhou_expanded"})])
    write_geojson(out / "roads_source.geojson", roads)
    write_geojson(out / "facility_candidates.geojson", facilities)
    for size in (1000, 2000):
        write_geojson(out / f"risk_units_{size}m.geojson",
                      [(transform(cell, backward, interleaved=False), {"unit_id": uid})
                       for uid, cell in grid(region, size)])
    qc = {"sources": [fingerprint(water), fingerprint(pbf)], "domain_km2": region.area / 1e6,
          "roads": len(roads), "facility_objects_osm": len(facilities),
          "facility_status": "UNKNOWN", "crs": "EPSG:32649"}
    (out / "source_qc.json").write_text(json.dumps(qc, indent=2)+"\n", encoding="utf-8")
    print(qc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("water", "pbf", "out"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
