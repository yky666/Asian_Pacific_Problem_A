"""Inventory mapped storage and industrial features near A5 candidate junctions."""
import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path

import osmium
from pyproj import Transformer
from shapely.geometry import LineString, Point, Polygon


RADIUS_M = 500


def run(pbf, hubs_csv, output):
    with hubs_csv.open(newline="", encoding="utf8") as f:
        rows = [row for row in csv.DictReader(f) if row["site"].startswith("backup_")]
    hubs = {row["site"]: (float(row["lon"]), float(row["lat"])) for row in rows}
    project = Transformer.from_crs(4326, 32649, always_xy=True)
    points = {site: Point(project.transform(*ll)) for site, ll in hubs.items()}
    nearby = {site: [] for site in hubs}
    anchor_tags = {}
    anchor_ids = {int(row["osm_node"]): row["site"] for row in rows}
    for element in osmium.FileProcessor(pbf).with_locations():
        if element.is_node() and element.id in anchor_ids:
            anchor_tags[anchor_ids[element.id]] = dict(element.tags)
        tags = dict(element.tags)
        keys = ("building", "landuse", "industrial", "amenity", "man_made", "office", "shop", "name")
        if not any(k in tags for k in keys):
            continue
        if element.is_node():
            coords = [(element.lon, element.lat)]
        elif element.is_way():
            coords = [(n.lon, n.lat) for n in element.nodes if n.location.valid()]
        else:
            continue
        if not coords:
            continue
        lon, lat = zip(*coords)
        pad = .006
        if not any(min(lon)-pad <= x <= max(lon)+pad and min(lat)-pad <= y <= max(lat)+pad
                   for x, y in hubs.values()):
            continue
        xy = list(zip(*project.transform(lon, lat)))
        geom = (Point(xy[0]) if len(xy)==1 else Polygon(xy) if len(xy)>=4 and xy[0]==xy[-1] else LineString(xy))
        relevant = {k: tags[k] for k in keys if k in tags}
        for site, point in points.items():
            distance = geom.distance(point)
            if distance <= RADIUS_M:
                nearby[site].append(dict(osm_id=element.id, type="node" if element.is_node() else "way",
                                         distance_m=round(distance, 2), tags=relevant))
    for rows in nearby.values():
        rows.sort(key=lambda r: (r["distance_m"], r["type"], r["osm_id"]))
    with pbf.open("rb") as f:
        pbf_sha256 = file_digest(f, "sha256").hexdigest()
    data = dict(source=pbf.name, pbf_sha256=pbf_sha256, radius_m=RADIUS_M, anchor_tags=anchor_tags, nearby=nearby,
                scope="Mapped features only. No assessment of loading access, dry storage or available capacity.")
    output.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    print({site: len(rows) for site, rows in nearby.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pbf", "hubs_csv", "output"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
