"""Fetch only event-screened GEOID-Flood layers using checked archive byte ranges."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import gzip
import hashlib
import json
from pathlib import Path
from threading import local
from time import monotonic, sleep

import requests


BASE = "https://huggingface.co/datasets/links-ads/geoid-flood"
LAYERS = {"label", "cloudmask", "s1rtc", "s2l2a", "validity"}
NETWORK = local()


def make_plan(index_path, manifest, split):
    with manifest.open(newline="", encoding="utf-8") as f:
        tile_ids = {f"{r['event_id']}-{r['tile_id']}-{r['bbox_id']}" for r in csv.DictReader(f)}
    with gzip.open(index_path, "rt") as f:
        index = json.load(f)["shards"]
    inventory = {}
    for shard in index:
        parts = shard["path"].split("/")
        layer = parts[-2]
        if parts[0] != "geoid-flood" or parts[-3] != split or layer not in LAYERS:
            continue
        for member, (offset, length, checksum) in zip(shard["members"], shard["member_index"], strict=True):
            name = Path(member).name
            tile = name.split("_", 1)[0]
            if tile not in tile_ids or layer == "s1rtc" and "_post_" not in name:
                continue
            key = (tile, layer)
            if key in inventory:
                raise ValueError(f"Duplicate layer {key}")
            inventory[key] = {"tile": tile, "layer": layer, "file": member, "offset": offset,
                              "size": length, "sha256": checksum, "shard": shard["path"]}
    missing = {(tile, layer) for tile in tile_ids for layer in LAYERS} - inventory.keys()
    if missing:
        raise ValueError(f"{len(missing)} missing layer(s), first: {sorted(missing)[:10]}")
    return list(inventory.values())


def batches(rows):
    pending, stop = [], 0
    for row in sorted(rows, key=lambda entry: (entry["shard"], entry["offset"])):
        if pending and (pending[0]["shard"] != row["shard"] or row["offset"] - stop > 4096
                        or row["offset"] + row["size"] - pending[0]["offset"] > 32*1024**2):
            yield pending
            pending = []
        pending.append(row)
        stop = row["offset"] + row["size"]
    if pending:
        yield pending


def fetch(group, output, revision):
    if not hasattr(NETWORK, "session"):
        NETWORK.session = requests.Session()
    first, last = group[0], group[-1]
    start, end = first["offset"], last["offset"] + last["size"] - 1
    url = f"{BASE}/resolve/{revision}/{first['shard']}"
    for attempt in range(5):
        try:
            with NETWORK.session.get(url, headers={"Range": f"bytes={start}-{end}"},
                                     timeout=(12, 85), stream=True) as response:
                extent = response.headers.get("Content-Range", "")
                if response.status_code != 206 or not extent.startswith(f"bytes {start}-{end}/"):
                    raise OSError(f"Bad HTTP range: {response.status_code} {extent}")
                payload = response.content
            if len(payload) != end - start + 1:
                raise OSError("Short range response")
            for member in group:
                pos = member["offset"] - start
                data = memoryview(payload)[pos:pos + member["size"]]
                if hashlib.sha256(data).hexdigest() != member["sha256"]:
                    raise OSError(f"Unverified content {member['file']}")
                dest = output / member["file"]
                dest.parent.mkdir(parents=True, exist_ok=True)
                temp = dest.with_suffix(".part")
                temp.write_bytes(data)
                temp.replace(dest)
            return len(group), sum(row["size"] for row in group)
        except (OSError, requests.RequestException):
            if attempt == 4:
                raise
            sleep(2**attempt)


def main(args):
    rows = make_plan(args.index, args.manifest, args.split)
    args.out.mkdir(parents=True, exist_ok=True)
    args.report.mkdir(parents=True, exist_ok=True)
    plan = {"dataset": BASE, "revision": args.revision, "split": args.split, "files": rows,
            "tiles": len(rows)//len(LAYERS), "source_bytes": sum(r["size"] for r in rows)}
    plan_file = args.report/"inventory.json"
    if plan_file.exists() and json.loads(plan_file.read_bytes()) != plan:
        raise ValueError("Existing inventory has different inputs")
    plan_file.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    remaining = [r for r in rows if not (p := args.out/r["file"]).is_file() or p.stat().st_size != r["size"]]
    downloaded = len(rows) - len(remaining)
    received = plan["source_bytes"] - sum(r["size"] for r in remaining)
    if args.plan_only:
        print(json.dumps({k:v for k,v in plan.items() if k != "files"}), flush=True)
        return
    groups = sorted(batches(remaining), key=lambda group: (
        group[0]["layer"] in {"s1rtc", "s2l2a"}, group[0]["tile"], group[0]["layer"]))
    failures = []
    stride = 0
    last_progress = monotonic()
    print(f"Resume with {downloaded}/{len(rows)} members and {received/1e9:.2f} GB already present", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(fetch, group, args.out, args.revision): group for group in groups}
        for job in as_completed(pending):
            try:
                count, size = job.result()
                downloaded += count
                received += size
            except (OSError, requests.RequestException) as error:
                failures.append({"first_member": pending[job][0]["file"], "error": str(error)})
            if downloaded//100 > stride or monotonic() - last_progress >= 60 or job.exception() is not None:
                stride = downloaded//100
                last_progress = monotonic()
                print(f"Verified members {downloaded}/{len(rows)}; {received/1e9:.2f} GB; failures {len(failures)}", flush=True)
    result = {"files": downloaded, "expected": len(rows), "bytes": received,
              "status": "COMPLETE" if downloaded == len(rows) else "INCOMPLETE", "failures": failures}
    (args.report/"download_result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k:v for k,v in result.items() if k != "failures"}), flush=True)
    if downloaded != len(rows):
        raise RuntimeError("One or more byte ranges failed, rerun to resume")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("index", "manifest", "out", "report"):
        p.add_argument(field, type=Path)
    p.add_argument("--split", choices=("train", "test"), default="train")
    p.add_argument("--revision", required=True)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--plan-only", action="store_true")
    main(p.parse_args())
