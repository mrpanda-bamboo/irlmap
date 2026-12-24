"""swissALTI3D (swisstopo LiDAR terrain model, 0.5 m) with a small in-memory tile cache.

Tiles are 1 x 1 km GeoTIFFs (2000 x 2000 float32). Only the tiles a map
touches are downloaded; sampling works across tile borders.
"""

from __future__ import annotations

import io
import json
import re
from collections import OrderedDict

import numpy as np
from PIL import Image

from .. import net
from ..geo import Frame

STAC_ITEMS = "https://data.geo.admin.ch/api/stac/v0.9/collections/{collection}/items"
GSD = 0.5
PX = int(1000 / GSD)

Image.MAX_IMAGE_PIXELS = None


def stac_items(collection: str, bbox_wgs84):
    """All STAC items of a swisstopo collection intersecting (south, west, north, east)."""
    s, w, n, e = bbox_wgs84
    url = STAC_ITEMS.format(collection=collection)
    params = {"bbox": f"{w},{s},{e},{n}", "limit": 100}
    items = []
    while url:
        page = json.loads(net.fetch(url, params=params, suffix=".json"))
        items.extend(page.get("features", []))
        nxt = [l for l in page.get("links", []) if l.get("rel") == "next"]
        url = nxt[0]["href"] if nxt else None
        params = None
    return items


class DemStore:
    def __init__(self, frame: Frame, bbox_wgs84, log=print, cache_tiles: int = 12,
                 collection: str = "ch.swisstopo.swissalti3d"):
        """collection: swissALTI3D (terrain) or "ch.swisstopo.swisssurface3d-raster" (surface incl. buildings)."""
        self.frame = frame
        self.urls = {}
        for it in stac_items(collection, bbox_wgs84):
            m = re.search(r"_(\d{4})_(\d{4})-(\d{4})", it["id"])
            if not m:
                continue
            year, ek, nk = map(int, m.groups())
            for a in it["assets"].values():
                if a["href"].endswith(".tif") and abs(float(a.get("eo:gsd", 0)) - GSD) < 1e-6:
                    if (ek, nk) not in self.urls or self.urls[(ek, nk)][0] < year:
                        self.urls[(ek, nk)] = (year, a["href"])
        self._cache: OrderedDict = OrderedDict()
        self._max = cache_tiles
        self.log = log

    def __getstate__(self):
        # For worker processes: no tile cache (re-read from the disk cache), no log callback.
        d = dict(self.__dict__)
        d["_cache"], d["log"] = OrderedDict(), print
        return d

    def prefetch(self, keys, progress=None, gate=None):
        """Download the given 1 km tiles to the disk cache in parallel."""
        urls = [self.urls[k][1] for k in keys if k in self.urls]
        net.fetch_many(urls, workers=6, suffix=".tif", progress=progress, gate=gate)

    def km_tiles_for(self, xmin, ymin, xmax, ymax):
        e0, n0 = self.frame.e0, self.frame.n0
        return [(ek, nk) for ek in range(int((e0 + xmin) // 1000), int((e0 + xmax) // 1000) + 1)
                for nk in range(int((n0 + ymin) // 1000), int((n0 + ymax) // 1000) + 1)]

    def _tile(self, key):
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        arr = None
        if key in self.urls:
            blob = net.fetch(self.urls[key][1], suffix=".tif")
            arr = np.array(Image.open(io.BytesIO(blob)), dtype=np.float32)[:PX, :PX]
            arr[arr < -1000] = np.nan
        self._cache[key] = arr
        if len(self._cache) > self._max:
            self._cache.popitem(last=False)
        return arr

    def sample(self, x, y) -> np.ndarray:
        """Bilinear heights (m a.s.l.) at local coordinates. NaN outside coverage."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        e = x + self.frame.e0
        n = y + self.frame.n0
        # Continuous pixel coordinates in the global LV95 0.5 m pixel grid (pixel centres at +0.25).
        gc = (e - 0.25) / GSD
        gr = (n - 0.25) / GSD
        c0 = np.floor(gc).astype(np.int64)
        r0 = np.floor(gr).astype(np.int64)
        fc = gc - c0
        fr = gr - r0
        out = np.zeros(x.shape)
        for dc, dr, wgt in ((0, 0, (1 - fc) * (1 - fr)), (1, 0, fc * (1 - fr)),
                            (0, 1, (1 - fc) * fr), (1, 1, fc * fr)):
            out += wgt * self._pixels(c0 + dc, r0 + dr)
        return out

    def _pixels(self, col, row):
        """Values at global pixel indices (col east, row north)."""
        ek = np.floor_divide(col, PX)
        nk = np.floor_divide(row, PX)
        out = np.full(col.shape, np.nan)
        keys = set(zip(ek.ravel().tolist(), nk.ravel().tolist()))
        for key in keys:
            arr = self._tile(key)
            if arr is None:
                continue
            m = (ek == key[0]) & (nk == key[1])
            lc = col[m] - key[0] * PX
            lr = PX - 1 - (row[m] - key[1] * PX)  # GeoTIFF rows run north to south
            out[m] = arr[lr, lc]
        return out
