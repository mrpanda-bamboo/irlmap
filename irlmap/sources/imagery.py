"""SWISSIMAGE orthophoto via swisstopo WMTS in the native LV95 tile matrix.

Level 28 is 10 cm/px, level 27 25 cm/px. The EPSG:2056 matrix is axis-aligned
with our frame, so a map tile is just a crop of the WMTS mosaic.
"""

from __future__ import annotations

import io
import math

from PIL import Image

from .. import net
from ..geo import TILE, Frame

WMTS = "https://wmts.geo.admin.ch/1.0.0/ch.swisstopo.swissimage/default/current/2056/{z}/{col}/{row}.jpeg"
ORIGIN_E, ORIGIN_N = 2420000.0, 1350000.0
RES = {24: 1.5, 25: 1.0, 26: 0.5, 27: 0.25, 28: 0.1}
# Each terrain texture carries a thin border of the neighbouring photo (this share of its width on
# every side; the terrain UVs skip it). Without it, texture filtering and mip maps blend in the
# opposite edge of the same image and every tile border shows as a thin line.
PAD = 1 / 128


def _keys(frame: Frame, i: int, j: int, z: int, pad: float = 0.0):
    res = RES[z]
    span = 256 * res
    size = TILE / (1 - 2 * pad)                 # ground covered by the image
    e0, n0 = frame.e0 + i * TILE - pad * size, frame.n0 + j * TILE - pad * size
    c0 = int(math.floor((e0 - ORIGIN_E) / span))
    c1 = int(math.floor((e0 + size - 1e-6 - ORIGIN_E) / span))
    r0 = int(math.floor((ORIGIN_N - (n0 + size) + 1e-6) / span))
    r1 = int(math.floor((ORIGIN_N - n0) / span))
    return [(c, r) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)], (c0, r0, e0, n0, res, span, size)


def urls_for(frame: Frame, i: int, j: int, z: int, pad: float = PAD):
    keys, _ = _keys(frame, i, j, z, pad)
    return [WMTS.format(z=z, col=c, row=r) for c, r in keys]


def tile_image(frame: Frame, i: int, j: int, px: int, z: int, pad: float = 0.0) -> Image.Image:
    """Orthophoto of map tile (i, j) as px x px RGB, row 0 = north edge. With pad > 0 the image
    reaches that share of its width beyond the tile on every side (see PAD)."""
    keys, (c0, r0, e0, n0, res, span, size) = _keys(frame, i, j, z, pad)
    cols = max(c for c, _ in keys) - c0 + 1
    rows = max(r for _, r in keys) - r0 + 1
    mosaic = Image.new("RGB", (cols * 256, rows * 256), (96, 110, 80))
    for c, r in keys:
        blob = net.fetch(WMTS.format(z=z, col=c, row=r), suffix=".jpg", allow_404=True)
        if blob:
            mosaic.paste(Image.open(io.BytesIO(blob)).convert("RGB"), ((c - c0) * 256, (r - r0) * 256))
    left = (e0 - (ORIGIN_E + c0 * span)) / res
    top = ((ORIGIN_N - r0 * span) - (n0 + size)) / res
    return mosaic.resize((px, px), Image.LANCZOS, box=(left, top, left + size / res, top + size / res))
