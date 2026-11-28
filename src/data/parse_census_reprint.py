"""Extract township resident population from the archived census reprint."""

import argparse
import csv
import hashlib
from html import unescape
import json
from pathlib import Path
import re


SOURCE_URL = "https://tjgb.hongheiku.com/15533.html"
SOURCE_ID = "census-2020-reprint"


def convert(source, destination, audit):
    raw = source.read_bytes()
    html = raw.decode("utf-8")
    tables = [table for table in re.findall(r"<table\b.*?</table>", html, re.I | re.S)
              if "横州镇" in table and "校椅镇" in table and "人口数" in table]
    if len(tables) != 1:
        raise ValueError("Could not uniquely identify Table 1")
    county_total = None
    towns = {}
    for row in re.findall(r"<tr\b.*?</tr>", tables[0], re.I | re.S):
        fields = [unescape(re.sub(r"<[^>]+>", "", cell)).strip()
                  for cell in re.findall(r"<td\b[^>]*>(.*?)</td>", row, re.I | re.S)]
        if len(fields) != 4 or not fields[1].isdigit():
            continue
        name, count = re.sub(r"\s+", "", fields[0]), int(fields[1])
        if name == "全县":
            county_total = count
        elif name.endswith(("镇", "乡")) and name not in towns:
            towns[name] = count
        else:
            raise ValueError(f"Unexpected area: {name}")
    if len(towns) != 17 or sum(towns.values()) != county_total:
        raise ValueError("Township figures do not reconcile to the published total")
    with destination.open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["township_name_2020", "resident_population", "reference_time_bjt", "value_type", "source_id"])
        for name, count in towns.items():
            writer.writerow([name, count, "2020-11-01T00:00:00+08:00", "OBSERVATION", SOURCE_ID])
    with audit.open("x", encoding="utf-8") as stream:
        json.dump({"source_url": SOURCE_URL, "source_type": "public reprint of county census bulletin",
                   "raw_file": source.as_posix(), "raw_sha256": hashlib.sha256(raw).hexdigest(),
                   "raw_bytes": len(raw), "table_number": 1, "townships": len(towns),
                   "county_total": county_total, "derived_file": destination.as_posix(),
                   "derived_sha256": hashlib.sha256(destination.read_bytes()).hexdigest()}, stream, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("audit", type=Path)
    args = parser.parse_args()
    convert(args.source, args.destination, args.audit)
