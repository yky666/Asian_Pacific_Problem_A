"""Clip the GLO-30 DSM to the buffered AOI and add EGM2008 geoid undulation."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from pyproj import Transformer
import rasterio
from rasterio.merge import merge


def run(out, geoid, tiles):
    with ExitStack() as stack:
        datasets = [stack.enter_context(rasterio.open(path)) for path in tiles]
        merged, affine = merge(datasets, bounds=(109.10,22.77,109.43,23.10),
                               dtype="float32", nodata=-9999, masked=True)
        src = datasets[0]
        profile = dict(driver="GTiff", count=1, dtype="float32", crs=src.crs,
                       transform=affine, width=merged.shape[2], height=merged.shape[1], nodata=-9999)
    rr, cc = np.indices(merged.shape[1:])
    lon, lat = affine * (cc+.5, rr+.5)
    operation = Transformer.from_pipeline(f"+proj=vgridshift +grids={geoid.resolve()} +multiplier=1")
    _, _, correction = operation.transform(lon, lat, np.zeros_like(lon), errcheck=True)
    if not np.isfinite(correction).all() or np.ptp(correction)>20:
        raise ValueError("Invalid geoid undulation over the study region")
    with rasterio.open(out,"w",**profile) as ds:
        ds.write(np.where(np.ma.getmaskarray(merged[0]),-9999,merged[0]+correction).astype("float32"),1)
        ds.update_tags(vertical_datum="WGS84 ellipsoid", source_datum="EGM2008",
                       geoid_grid=geoid.name, undulation_m_min=float(correction.min()),
                       undulation_m_max=float(correction.max()))
    print(f"Geoid undulation {correction.min():.3f} to {correction.max():.3f} m")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("geoid",type=Path)
    p.add_argument("tiles",type=Path,nargs="+")
    run(**vars(p.parse_args()))
