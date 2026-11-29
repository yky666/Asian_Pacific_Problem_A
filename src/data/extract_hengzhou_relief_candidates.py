"""Extract mapped relief facility candidates within a buffered Hengzhou window."""
import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path

import osmium
from shapely.geometry import Point, Polygon, box

# An explicit rectangle extends the study bounds by roughly 3 km.
BBOX=(109.14,22.83,109.41,23.07)


def category(tags):
    amenity,emergency,building=(tags.get(k) for k in ("amenity","emergency","building"))
    if amenity in {"hospital","clinic","doctors"} or tags.get("healthcare") in {"hospital","clinic","doctor"}:
        return "medical"
    if emergency=="shelter" or (amenity=="shelter" and tags.get("shelter_type")!="public_transport"):
        return "shelter_candidate"
    if amenity in {"school","college","community_centre","social_facility"}:
        return "assembly_candidate"
    if building=="warehouse" or tags.get("industrial")=="warehouse":
        return "storage_candidate"
    if tags.get("place") in {"town","village","hamlet","suburb","neighbourhood"}:
        return "settlement_survey_lead"
    return None


def run(source,out):
    window=box(*BBOX)
    catalog=[]
    # Area assembly captures tagged open/closed ways and multipolygon facilities.
    for item in osmium.FileProcessor(source).with_locations().with_areas():
        if not (item.is_node() or item.is_area()):
            continue
        tags=item.tags
        kind=category(tags)
        if not kind:
            continue
        if item.is_node():
            if not item.location.valid():
                continue
            point=Point(item.lon,item.lat)
            source_type="node"
            osm_id=item.id
        else:
            polygons=[Polygon([(v.lon,v.lat) for v in ring]) for ring in item.outer_rings()]
            polygons=[p for p in polygons if p.is_valid and p.intersects(window)]
            if not polygons:
                continue
            point=max(polygons,key=lambda p:p.area).intersection(window).representative_point()
            source_type="way" if item.from_way() else "relation"
            osm_id=item.orig_id()
        if window.covers(point):
            catalog.append(dict(osm_type=source_type,osm_id=osm_id,category=kind,
                name=tags.get("name",""),lon=point.x,lat=point.y,capacity="unknown",
                event_operation="unknown",entry_verified=False,osm_capacity_tag=tags.get("capacity",""),
                source_tags={k:tags[k] for k in ("amenity","healthcare","emergency","building","shelter_type","industrial","place")
                             if k in tags}))
    catalog.sort(key=lambda x:(x["category"],x["osm_type"],x["osm_id"]))
    out.mkdir(parents=True,exist_ok=False)
    fields=list(catalog[0]) if catalog else ["osm_type","osm_id","category","name","lon","lat","capacity",
                                            "event_operation","entry_verified","osm_capacity_tag","source_tags"]
    with (out/"candidates.csv").open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(dict(r,source_tags=json.dumps(r["source_tags"],ensure_ascii=False)) for r in catalog)
    features=[dict(type="Feature",properties=r,geometry=dict(type="Point",coordinates=[r["lon"],r["lat"]]))
              for r in catalog]
    (out/"candidates.geojson").write_text(json.dumps(dict(type="FeatureCollection",features=features),
                 ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    with source.open("rb") as f: digest=file_digest(f,"sha256").hexdigest()
    result=dict(source=source.name,source_sha256=digest,bbox=BBOX,rows=len(catalog),
                counts={k:sum(r["category"]==k for r in catalog) for k in sorted({r["category"] for r in catalog})},
                capacity_and_event_status="unknown",coordinates="mapped points or representative area points, not entrance surveys")
    (out/"summary.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    run(**vars(p.parse_args()))
