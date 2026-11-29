"""Draw exact categorical cell boundaries in kilometre coordinates for PDF maps."""
from collections import defaultdict

from matplotlib.path import Path
from matplotlib.patches import PathPatch
import numpy as np
from rasterio.features import shapes
from rasterio.transform import from_bounds


def category_paths(data, extent):
    """Group native connected polygons by value, retaining all polygon rings."""
    left, right, bottom, top = extent
    transform = from_bounds(left, bottom, right, top, data.shape[1], data.shape[0])
    grouped = defaultdict(list)
    for geometry, value in shapes(data.astype("uint8", copy=False), transform=transform):
        rings = []
        for ring in geometry["coordinates"]:
            vertices = np.asarray(ring)
            codes = np.full(len(vertices), Path.LINETO, dtype=np.uint8)
            codes[0], codes[-1] = Path.MOVETO, Path.CLOSEPOLY
            rings.append(Path(vertices, codes))
        grouped[int(value)].append(Path.make_compound_path(*rings))
    return {value: Path.make_compound_path(*paths) for value, paths in grouped.items()}


def draw_category_paths(ax, grouped, colors, zorder=0):
    """Place a map on fixed axes while allowing other annotations above it."""
    for index, path in grouped.items():
        ax.add_patch(PathPatch(path, fc=colors[index], ec="none", zorder=zorder))
