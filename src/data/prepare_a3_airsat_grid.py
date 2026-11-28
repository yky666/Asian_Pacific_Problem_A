"""Align the delivered AIRSAT-05 image and S1D-derived GFM products to the A3 grid."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def align(path, profile, resampling, src_nodata, nodata, dtype):
    geometry = {key: profile[key] for key in ("crs", "transform", "width", "height")}
    with rasterio.open(path) as dataset, WarpedVRT(
        dataset, **geometry, resampling=resampling, src_nodata=src_nodata, nodata=nodata, dtype=dtype
    ) as vrt:
        return vrt.read(1)


def run(grid, delivery, july4, july16, july16_catalog, out):
    out.mkdir(parents=True, exist_ok=False)
    image, = delivery.glob("*.tiff")
    metadata, = delivery.glob("*.meta.xml")
    meta = ET.parse(metadata).getroot()
    with rasterio.open(grid) as ds:
        source = ds.read()
        profile = ds.profile.copy()
        descriptions = ds.descriptions
    frame = source[6] == 1
    old_valid = source[7] == 1
    sar = align(image, profile, Resampling.average, 0, np.nan, "float32")
    measured = np.isfinite(sar) & (sar > 0) & frame
    optical = frame & (source[4] > 0) & np.isfinite(source[:3]).all(axis=0)
    jointly = measured & optical
    source[3] = np.where(measured, sar, np.nan)
    source[7] = jointly
    with rasterio.open(out/"input_grid.tif", "w", **profile) as ds:
        ds.write(source)
        ds.descriptions = (*descriptions[:3], "event_airsat_vv_dn", *descriptions[4:])
    collection = json.loads(july16_catalog.read_text(encoding="utf-8-sig"))
    scene, = [item for item in collection["features"] if "T104923" in item["id"]]
    layers = ("ensemble_water_extent", "exclusion_mask")
    ancillary = {}
    for layer in layers:
        path, = july4.glob(f"*_{layer}.tif")
        ancillary[f"july4_{layer}"] = align(path, profile, Resampling.nearest, 255, 255, "uint8")
        local = july16/f"{scene['id']}_{layer}.tif"
        ancillary[f"july16_{layer}"] = align(local, profile, Resampling.nearest, 255, 255, "uint8")
    early_water = ancillary["july4_ensemble_water_extent"]
    early_excluded = ancillary["july4_exclusion_mask"]
    late_water = ancillary["july16_ensemble_water_extent"]
    late_excluded = ancillary["july16_exclusion_mask"]
    early = frame & (early_excluded == 0) & np.isin(early_water, (0, 1))
    late = frame & (late_excluded == 0) & np.isin(late_water, (0, 1))
    paired = early & late
    gap = frame & ~old_valid
    a3_masks = dict(airsat_valid=measured, airs_optical_joint=jointly,
                    gfm_same_orbit_joint=paired, old_optical_gap_with_july4_gfm=gap & early,
                    july4_observed_water=early & (early_water == 1),
                    july16_observed_water=late & (late_water == 1))
    bands = np.stack([*(np.where(frame, band, 255) for band in ancillary.values()),
                      *(np.where(frame, band, 255) for band in a3_masks.values())]).astype("uint8")
    with rasterio.open(out/"comparison_support.tif", "w",
                       **{**profile, "count":len(bands), "dtype":"uint8", "nodata":255}) as ds:
        ds.write(bands)
        ds.descriptions = (*ancillary, *a3_masks)
    amount = lambda m: int(np.count_nonzero(m))/10000
    report = {"checked_utc": datetime.now(timezone.utc).isoformat(),
              "airsat_file": image.as_posix(), "airsat_sha256": digest(image), "xml_sha256": digest(metadata),
              "product_id": meta.findtext("Productid"), "radar_center_frequency_ghz": 9.6,
              "product_center_time_verbatim": meta.findtext("platform/CenterTime"),
              "gps_first_timestamp_verbatim": meta.findtext("GPS/GPSParam/TimeStamp"),
              "radiometry": "AIRSAT L2 uint16 VV DN; zeros excluded; no dB calibration applied",
              "gfm_sha256": {p.as_posix():digest(p) for folder in (july4, july16) for p in folder.glob("*.tif")},
              "gfm_july16": {"item":scene["id"], "assets":{k:scene["assets"][k]["href"] for k in layers}},
              "original_a3_grid_sha256":digest(grid),
              "areas_km2": {"aoi":amount(frame), "gf3b_with_optical":amount(old_valid),
                  "airsat_with_optical":amount(jointly), "airsat_only_with_optical":amount(jointly & ~old_valid),
                  "airsat_and_gf3b_with_optical":amount(jointly & old_valid),
                  "optical_gap_for_airsat":amount(frame & ~jointly),
                  **{key:amount(value) for key,value in a3_masks.items()},
                  "gfm_july4_water_on_same_support":amount(paired & (early_water == 1)),
                  "gfm_july16_water_on_same_support":amount(paired & (late_water == 1)),
                  "gfm_july16_wet_only":amount(paired & (late_water == 1) & (early_water == 0)),
                  "gfm_july4_wet_only":amount(paired & (early_water == 1) & (late_water == 0))}}
    (out/"prep.json").write_text(json.dumps(report, indent=2),encoding="utf-8")
    print(json.dumps(report["areas_km2"], indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("grid", "delivery", "july4", "july16", "july16_catalog", "out"):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
