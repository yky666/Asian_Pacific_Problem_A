"""Export a buffered vehicle graph using real OSM node IDs and road directions."""

import argparse
import hashlib
import json
from pathlib import Path

import osmium


SPEED = {"motorway":80,"trunk":65,"primary":55,"secondary":45,"tertiary":35,
         "unclassified":25,"residential":20,"living_street":10,"service":15,"track":12,"road":15}
for base in ("motorway","trunk","primary","secondary","tertiary"):
    SPEED[f"{base}_link"] = SPEED[base]*.65


def main(pbf, config, out):
    left,bottom,right,top = json.loads(config.read_bytes())["reservoir_search_bbox"]
    padding = .14
    left,bottom,right,top = left-padding,bottom-padding,right+padding,top+padding
    roads, facilities = [], []
    nodes = {}

    def in_box(x,y):
        return left<=x<=right and bottom<=y<=top

    for item in osmium.FileProcessor(pbf).with_locations():
        tags = item.tags
        way = item.is_way()
        highway = tags.get("highway")
        amenity = tags.get("amenity")
        medical = amenity in {"hospital","clinic","doctors"} or tags.get("healthcare") in {"hospital","clinic","doctor"}
        facility = medical or amenity in {"school","shelter"} or tags.get("emergency")=="shelter"
        if item.is_node():
            if facility and item.location.valid() and in_box(item.lon,item.lat):
                facilities.append(dict(osm_type="node",id=item.id,name=tags.get("name"),amenity=amenity,
                                       healthcare=tags.get("healthcare"),lon=item.lon,lat=item.lat))
            continue
        if not way or not (highway in SPEED or facility):
            continue
        geometry = [(n.ref,n.lon,n.lat) for n in item.nodes if n.location.valid()]
        if not geometry or not any(in_box(x,y) for _,x,y in geometry):
            continue
        if facility:
            outline = geometry[:-1] if len(geometry)>1 and geometry[0]==geometry[-1] else geometry
            facilities.append(dict(osm_type="way",id=item.id,name=tags.get("name"),amenity=amenity,
                healthcare=tags.get("healthcare"),lon=sum(n[1] for n in outline)/len(outline),
                lat=sum(n[2] for n in outline)/len(outline)))
        if highway not in SPEED or len(geometry)!=len(item.nodes):
            continue
        access = tags.get("motor_vehicle",tags.get("vehicle",tags.get("access")))
        if access in {"no","private","agricultural","forestry","customers"}:
            continue
        oneway = tags.get("oneway","yes" if highway=="motorway" or tags.get("junction")=="roundabout" else "no")
        reverse, forward = oneway not in {"yes","1","true"}, oneway!="-1"
        for (a,x1,y1),(b,x2,y2) in zip(geometry,geometry[1:]):
            if a==b or not (in_box(x1,y1) or in_box(x2,y2)):
                continue
            nodes[a],nodes[b] = (x1,y1),(x2,y2)
            roads.append(dict(a=a,b=b,way=item.id,speed_kmh=SPEED[highway],class_name=highway,
                              ref=tags.get("ref"),name=tags.get("name"),bridge=tags.get("bridge"),
                              forward=forward,reverse=reverse))
    if not roads:
        raise ValueError("No OSM graph in buffered study area")
    with pbf.open("rb") as f:
        checksum=hashlib.file_digest(f,"sha256").hexdigest()
    out.write_text(json.dumps(dict(nodes=nodes,roads=roads,facilities_osm=facilities,
        source=str(pbf),sha256=checksum,bbox=[left,bottom,right,top]),ensure_ascii=False),encoding="utf-8")
    print(len(nodes),len(roads),len(facilities))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ("pbf","config","out"):
        parser.add_argument(field,type=Path)
    main(**vars(parser.parse_args()))
