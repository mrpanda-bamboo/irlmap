"""Coordinates and the tiled build region.

Maps are built in a local metric frame: x east, y north, z up, in metres,
with the origin at a point on the 128 m tile grid near the map centre. The
frame is a plain offset of the Swiss LV95 grid (EPSG:2056), so swisstopo data
lines up without resampling.

The region is a set of 128 m tiles: a square for area maps, or a corridor
along the route for road maps. Only these tiles are downloaded and built.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

TILE = 128.0
CH_BBOX = (5.95, 45.81, 10.50, 47.81)  # lon_min, lat_min, lon_max, lat_max


def wgs84_to_lv95(lat, lon):
    """swisstopo's approximate formulas (accuracy ~1 m). Works on arrays."""
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    phi = (lat * 3600.0 - 169028.66) / 10000.0
    lam = (lon * 3600.0 - 26782.5) / 10000.0
    e = (2600072.37 + 211455.93 * lam - 10938.51 * lam * phi
         - 0.36 * lam * phi ** 2 - 44.54 * lam ** 3)
    n = (1200147.07 + 308807.95 * phi + 3745.25 * lam ** 2 + 76.63 * phi ** 2
         - 194.56 * lam ** 2 * phi + 119.79 * phi ** 3)
    return e, n


def lv95_to_wgs84(e, n):
    e = np.asarray(e, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    y = (e - 2600000.0) / 1e6
    x = (n - 1200000.0) / 1e6
    lam = (2.6779094 + 4.728982 * y + 0.791484 * y * x + 0.1306 * y * x ** 2
           - 0.0436 * y ** 3)
    phi = (16.9023892 + 3.238272 * x - 0.270978 * y ** 2 - 0.002528 * x ** 2
           - 0.0447 * y ** 2 * x - 0.0140 * x ** 3)
    return phi * 100.0 / 36.0, lam * 100.0 / 36.0


def in_switzerland(lat: float, lon: float) -> bool:
    return CH_BBOX[0] <= lon <= CH_BBOX[2] and CH_BBOX[1] <= lat <= CH_BBOX[3]


@dataclass
class Frame:
    e0: float  # LV95 of the local origin
    n0: float

    @classmethod
    def around(cls, lat: float, lon: float) -> "Frame":
        e, n = wgs84_to_lv95(lat, lon)
        return cls(math.floor(float(e) / TILE) * TILE, math.floor(float(n) / TILE) * TILE)

    def to_local(self, lat, lon):
        e, n = wgs84_to_lv95(lat, lon)
        return e - self.e0, n - self.n0

    def to_wgs84(self, x, y):
        return lv95_to_wgs84(np.asarray(x) + self.e0, np.asarray(y) + self.n0)

    @property
    def center_wgs84(self):
        lat, lon = self.to_wgs84(0.0, 0.0)
        return float(lat), float(lon)


@dataclass
class Region:
    frame: Frame
    tiles: set = field(default_factory=set)        # {(i, j)}: tile covers [i*T, (i+1)*T) x [j*T, ...)
    route: np.ndarray | None = None                # (k, 2) local route centreline (road maps)

    @property
    def bounds(self):
        """(xmin, ymin, xmax, ymax) of all tiles."""
        i = [t[0] for t in self.tiles]
        j = [t[1] for t in self.tiles]
        return min(i) * TILE, min(j) * TILE, (max(i) + 1) * TILE, (max(j) + 1) * TILE

    def contains(self, x, y):
        """Vectorised: True where (x, y) lies on one of the region's tiles."""
        i = np.floor(np.asarray(x) / TILE).astype(np.int64)
        j = np.floor(np.asarray(y) / TILE).astype(np.int64)
        keys = set(self.tiles)
        return np.array([(a, b) in keys for a, b in zip(np.ravel(i), np.ravel(j))]).reshape(np.shape(i))

    def wgs84_bbox(self, margin=50.0):
        x0, y0, x1, y1 = self.bounds
        lat, lon = self.frame.to_wgs84(np.array([x0 - margin, x1 + margin, x1 + margin, x0 - margin]),
                                       np.array([y0 - margin, y0 - margin, y1 + margin, y1 + margin]))
        return float(lat.min()), float(lon.min()), float(lat.max()), float(lon.max())

    @property
    def area_km2(self):
        return len(self.tiles) * TILE * TILE / 1e6


def square_region(lat: float, lon: float, size_m: float) -> Region:
    frame = Frame.around(lat, lon)
    cx, cy = frame.to_local(lat, lon)
    k = max(1, int(round(size_m / TILE)))
    i0 = int(math.floor(float(cx) / TILE - k / 2 + 0.5))
    j0 = int(math.floor(float(cy) / TILE - k / 2 + 0.5))
    return Region(frame, {(i0 + a, j0 + b) for a in range(k) for b in range(k)})


def corridor_region(frame: Frame, route_xy: np.ndarray, width_m: float) -> Region:
    """All tiles whose square comes within width_m of the route polyline."""
    tiles = set()
    reach = width_m + TILE * 0.71
    lo = np.floor((route_xy.min(axis=0) - reach) / TILE).astype(int)
    hi = np.floor((route_xy.max(axis=0) + reach) / TILE).astype(int)
    ii, jj = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), indexing="ij")
    centers = np.column_stack([(ii.ravel() + 0.5) * TILE, (jj.ravel() + 0.5) * TILE])
    d = polyline_distance(centers, route_xy)
    for (a, b), dist in zip(zip(ii.ravel(), jj.ravel()), d):
        if dist <= reach:
            tiles.add((int(a), int(b)))
    return Region(frame, tiles, route_xy)


def polyline_distance(pts: np.ndarray, line: np.ndarray, chunk: int = 4096) -> np.ndarray:
    """Distance from each point to a polyline."""
    out = np.full(len(pts), np.inf)
    a, b = line[:-1], line[1:]
    d = b - a
    dd = np.maximum((d * d).sum(1), 1e-12)
    for s in range(0, len(pts), chunk):
        p = pts[s:s + chunk, None, :]
        t = np.clip(((p - a) * d).sum(-1) / dd, 0, 1)
        q = a + t[..., None] * d
        out[s:s + chunk] = np.sqrt(((p - q) ** 2).sum(-1)).min(axis=1)
    return out
