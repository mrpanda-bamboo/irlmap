"""Distant land: the hills and mountains around the track, out to FAR_RADIUS.

The detailed terrain only covers the corridor or area; beyond it the world simply ended (Glarus: the
Glaernisch rock wall, 20-34 deg above the horizon, was missing; at another place a forest hill ended in a cut
edge with sky under it). This is a light mesh with no collision:
  - near ring (up to NEAR_PAD beyond the track, 32 m grid, 1 km blocks, SWISSIMAGE 2.5 m),
  - far ring (128 m grid, 4 km blocks, SWISSIMAGE 10 m) out to FAR_RADIUS.
Heights: Terrarium elevation tiles (open data, the same the launcher's 3D preview uses), shifted to the
track's own swissALTI3D level; vertices on the edge of the detailed terrain take its exact height, so
there is no step where the two meet. Every open mesh edge has a skirt hanging down (no cracks)."""

from __future__ import annotations

import io
import math
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .. import net
from ..geo import TILE
from ..sources import imagery

TERRARIUM = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
DEM_ZOOM = 13               # ~13 m per pixel here
NEAR_PAD = 3000.0
# (sharper than before: 32 m grid / 2.5 m photo near, 10 m far; ridgelines were blunt and the
# hills beside the track looked blurred next to the 25 cm terrain)
NEAR_STEP, NEAR_BLOCK, NEAR_LEVEL = 16.0, 1024.0, 24     # SWISSIMAGE level 24 = 1.5 m
FAR_STEP, FAR_BLOCK, FAR_LEVEL = 64.0, 4096.0, 21        # level 21 = 5 m
FAR_RADIUS = 15000.0
TEX_PX = 1024
SKIRT = 25.0
WMTS_RES = {20: 10.0, 21: 5.0, 22: 2.5, 23: 2.0, 24: 1.5}
FOREST_H = 16.0            # canopy height added where the photo shows forest (the elevation tiles are bare ground)
FOREST_FADE = (60.0, 250.0)   # ... faded in from the edge of the detailed terrain (it has 3D trees)
SEAM_STEP = 16.0           # the difference to the detailed terrain is measured this often along its border ...
SEAM_REACH = 600.0         # ... and runs out over this distance (cliffs: the coarse heights are tens of metres off)
HAZE = (0.62, 0.68, 0.76)   # aerial perspective of the far ring: a touch of the sky colour ...
HAZE_MIX, HAZE_DESAT = 0.10, 0.18   # ... blended in, and the saturation taken down (photos shot
                                     # straight down at noon look too vivid kilometres away)


@dataclass
class FarBlock:
    name: str
    positions: np.ndarray
    normals: np.ndarray
    uvs: np.ndarray
    indices: np.ndarray
    image: Image.Image
    near: bool


def _merc(lat, lon, z):
    n = 2 ** z
    x = (np.asarray(lon) + 180.0) / 360.0 * n
    y = (1.0 - np.arcsinh(np.tan(np.radians(lat))) / math.pi) / 2.0 * n
    return x, y


class _Terrarium:
    """Elevation (m) at local points from Terrarium tiles covering the box (bilinear)."""

    def __init__(self, frame, box, gate=None):
        self.frame = frame
        x0, y0, x1, y1 = box
        lat, lon = frame.to_wgs84(np.array([x0, x1, x1, x0]), np.array([y0, y0, y1, y1]))
        tx, ty = _merc(lat, lon, DEM_ZOOM)
        self.c0, self.r0 = int(np.floor(tx.min())), int(np.floor(ty.min()))
        c1, r1 = int(np.floor(tx.max())), int(np.floor(ty.max()))
        cols, rows = c1 - self.c0 + 1, r1 - self.r0 + 1
        keys = [(c, r) for r in range(self.r0, r1 + 1) for c in range(self.c0, c1 + 1)]
        blobs = net.fetch_many([TERRARIUM.format(z=DEM_ZOOM, x=c, y=r) for c, r in keys], suffix=".png",
                               allow_404=True, gate=gate)
        self.h = np.full((rows * 256, cols * 256), np.nan, np.float32)
        for (c, r), blob in zip(keys, blobs):
            if not blob:
                continue
            a = np.asarray(Image.open(io.BytesIO(blob)).convert("RGB")).astype(np.float32)
            self.h[(r - self.r0) * 256:(r - self.r0 + 1) * 256, (c - self.c0) * 256:(c - self.c0 + 1) * 256] = \
                a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768

    def __call__(self, x, y):
        lat, lon = self.frame.to_wgs84(x, y)
        tx, ty = _merc(lat, lon, DEM_ZOOM)
        px, py = (tx - self.c0) * 256 - 0.5, (ty - self.r0) * 256 - 0.5
        H, W = self.h.shape
        px, py = np.clip(px, 0, W - 1.001), np.clip(py, 0, H - 1.001)
        i, j = np.floor(py).astype(int), np.floor(px).astype(int)
        fy, fx = py - i, px - j
        h = self.h
        return ((h[i, j] * (1 - fx) + h[i, j + 1] * fx) * (1 - fy)
                + (h[i + 1, j] * (1 - fx) + h[i + 1, j + 1] * fx) * fy)


def _image(frame, x0, y0, size, level, gate=None):
    """SWISSIMAGE of the square [x0, x0+size] x [y0, y0+size] (local), TEX_PX square, row 0 = north."""
    res = WMTS_RES[level]
    span = 256 * res
    e0, n0 = frame.e0 + x0, frame.n0 + y0
    c0 = int(math.floor((e0 - imagery.ORIGIN_E) / span))
    c1 = int(math.floor((e0 + size - 1e-6 - imagery.ORIGIN_E) / span))
    r0 = int(math.floor((imagery.ORIGIN_N - (n0 + size) + 1e-6) / span))
    r1 = int(math.floor((imagery.ORIGIN_N - n0) / span))
    keys = [(c, r) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]
    blobs = net.fetch_many([imagery.WMTS.format(z=level, col=c, row=r) for c, r in keys], suffix=".jpg",
                           allow_404=True, gate=gate)
    mosaic = Image.new("RGB", ((c1 - c0 + 1) * 256, (r1 - r0 + 1) * 256), (96, 110, 80))
    for (c, r), blob in zip(keys, blobs):
        if blob:
            mosaic.paste(Image.open(io.BytesIO(blob)).convert("RGB"), ((c - c0) * 256, (r - r0) * 256))
    left = (e0 - (imagery.ORIGIN_E + c0 * span)) / res
    top = ((imagery.ORIGIN_N - r0 * span) - (n0 + size)) / res
    return mosaic.resize((TEX_PX, TEX_PX), Image.LANCZOS, box=(left, top, left + size / res, top + size / res))


def _grid_block(x0, y0, size, step, keep_cell, height):
    """Grid mesh of the square with the cells keep_cell(cx, cy) -> bool, skirts on all open edges."""
    n = int(round(size / step))
    gx, gy = np.meshgrid(x0 + np.arange(n + 1) * step, y0 + np.arange(n + 1) * step)
    xs, ys = gx.ravel(), gy.ravel()
    quads = []
    for b in range(n):
        for a in range(n):
            if keep_cell(x0 + a * step, y0 + b * step):
                v = b * (n + 1) + a
                quads.append((v, v + 1, v + n + 2, v + n + 1))
    if not quads:
        return None
    zs = height(xs, ys)        # (after the cells: an empty block fetches nothing)
    q = np.array(quads)
    tris = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    P = np.column_stack([xs, ys, zs])
    fn = np.cross(P[tris[:, 1]] - P[tris[:, 0]], P[tris[:, 2]] - P[tris[:, 0]])
    vn = np.zeros_like(P)
    for c in range(3):
        np.add.at(vn, tris[:, c], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-9)
    # skirts: every edge of one triangle only (the block border and the holes of the detailed terrain)
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    key = np.sort(e, axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    open_e = e[cnt[inv.ravel()] == 1]
    used = np.unique(tris)
    remap = -np.ones(len(P), int)
    remap[used] = np.arange(len(used))
    P2, N2 = P[used], vn[used]
    tris = remap[tris]
    if len(open_e):
        a, b = remap[open_e[:, 0]], remap[open_e[:, 1]]
        base = len(P2)
        low = P2[np.r_[a, b]] - [0, 0, SKIRT]
        P2 = np.vstack([P2, low])
        N2 = np.vstack([N2, N2[np.r_[a, b]]])
        la, lb = base + np.arange(len(a)), base + len(a) + np.arange(len(a))
        # (wound like the top surface edge: the skirt faces outwards of the open edge)
        tris = np.vstack([tris, np.column_stack([b, a, la]), np.column_stack([b, la, lb])])
    uv = np.column_stack([(P2[:, 0] - x0) / size, (y0 + size - P2[:, 1]) / size])
    return P2, N2, uv.astype(np.float32), tris


def build(region, ground, log=print, gate=None) -> list[FarBlock]:
    """Blocks of distant land around the region. ground(x, y) -> height of the finished detailed
    terrain (None off it)."""
    x0, y0, x1, y1 = region.bounds
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    # near zone: the track box + NEAR_PAD, snapped out to whole far blocks
    nx0 = math.floor((x0 - NEAR_PAD) / FAR_BLOCK) * FAR_BLOCK
    ny0 = math.floor((y0 - NEAR_PAD) / FAR_BLOCK) * FAR_BLOCK
    nx1 = math.ceil((x1 + NEAR_PAD) / FAR_BLOCK) * FAR_BLOCK
    ny1 = math.ceil((y1 + NEAR_PAD) / FAR_BLOCK) * FAR_BLOCK
    R = FAR_RADIUS
    fx0, fy0 = math.floor((cx - R) / FAR_BLOCK) * FAR_BLOCK, math.floor((cy - R) / FAR_BLOCK) * FAR_BLOCK
    fx1, fy1 = math.ceil((cx + R) / FAR_BLOCK) * FAR_BLOCK, math.ceil((cy + R) / FAR_BLOCK) * FAR_BLOCK
    try:
        dem = _Terrarium(region.frame, (fx0, fy0, fx1, fy1), gate)
    except RuntimeError as e:
        log(f"Distant land skipped (elevation tiles not available: {e})")
        return []
    # level: the Terrarium data are not on the Swiss height system; shift them onto the detailed
    # terrain along its border
    tiles = region.tiles
    bx, by = [], []
    for (i, j) in tiles:
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            if (i + di, j + dj) not in tiles:
                bx.append((i + 0.5 + 0.5 * di) * TILE)
                by.append((j + 0.5 + 0.5 * dj) * TILE)
    bx, by = np.array(bx), np.array(by)
    gz = np.array([_ground_edge(ground, x, y) for x, y in zip(bx, by)], float)
    tz = dem(bx, by)
    ok = np.isfinite(gz) & np.isfinite(tz)
    shift = float(np.median(gz[ok] - tz[ok])) if ok.any() else 0.0
    seam = _seam(tiles, ground, dem, shift)

    def height(xs, ys):
        z = dem(xs, ys) + shift + seam(np.asarray(xs, float), np.asarray(ys, float))
        on = region.contains(xs, ys) | region.contains(xs - 0.01, ys - 0.01) | region.contains(xs - 0.01, ys) \
            | region.contains(xs, ys - 0.01)
        for k in np.flatnonzero(on):
            g = _ground_edge(ground, xs[k], ys[k])
            if np.isfinite(g):
                z[k] = g
        return np.nan_to_num(z, nan=float(np.nanmedian(z)) if np.isfinite(z).any() else 0.0)

    jobs = []
    for by_ in np.arange(ny0, ny1, NEAR_BLOCK):
        for bx_ in np.arange(nx0, nx1, NEAR_BLOCK):
            jobs.append(("near", bx_, by_, NEAR_BLOCK, NEAR_STEP, NEAR_LEVEL,
                         lambda x, y: (int(math.floor(x / TILE)), int(math.floor(y / TILE))) not in tiles))
    for by_ in np.arange(fy0, fy1, FAR_BLOCK):
        for bx_ in np.arange(fx0, fx1, FAR_BLOCK):
            if nx0 <= bx_ < nx1 and ny0 <= by_ < ny1:
                continue
            if math.hypot(bx_ + FAR_BLOCK / 2 - cx, by_ + FAR_BLOCK / 2 - cy) > R + FAR_BLOCK * 0.71:
                continue
            jobs.append(("far", bx_, by_, FAR_BLOCK, FAR_STEP, FAR_LEVEL, lambda x, y: True))
    out = []
    for kind, bx_, by_, size, step, level, keep in jobs:
        got = {}

        def lifted(xs, ys, bx_=bx_, by_=by_, size=size, level=level, got=got):
            # the photo first: forests stand up out of the ground (silhouettes on the ridges)
            got["img"] = _image(region.frame, bx_, by_, size, level, gate)
            fade = np.clip((_border_distance(xs, ys, bx, by) - FOREST_FADE[0]) / (FOREST_FADE[1] - FOREST_FADE[0]), 0, 1)
            return height(xs, ys) + FOREST_H * forest_mask(got["img"], bx_, by_, size, xs, ys) * fade

        g = _grid_block(bx_, by_, size, step, keep, lifted)
        if g is None:
            continue
        P, N, uv, tri = g
        img = haze(got["img"]) if kind == "far" else got["img"]
        out.append(FarBlock(f"{kind}_{int(bx_ // size)}_{int(by_ // size)}", P, N, uv, tri, img, kind == "near"))
    log(f"Distant land: {sum(b.near for b in out)} near and {sum(not b.near for b in out)} far blocks "
        f"out to {FAR_RADIUS / 1000:.0f} km (height shift {shift:+.1f} m)")
    return out


def _seam(tiles, ground, dem, shift):
    """f(xs, ys) -> what to add to the coarse heights so that they run smoothly into the detailed terrain."""
    pts = set()
    n = int(TILE // SEAM_STEP)
    for (i, j) in tiles:
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            if (i + di, j + dj) not in tiles:
                for k in range(n + 1):
                    a, b = k * SEAM_STEP, TILE * max(di + dj, 0)
                    pts.add((i * TILE + (b if di else a), j * TILE + (a if di else b)))
    q = np.array(sorted(pts), float).reshape(-1, 2)
    d = np.array([_ground_edge(ground, x, y) for x, y in q], float) - (dem(q[:, 0], q[:, 1]) + shift)
    q, d = q[np.isfinite(d)], d[np.isfinite(d)]

    def add(xs, ys, chunk=4000):
        out = np.zeros(len(xs))
        if not len(q):
            return out
        near = np.flatnonzero((xs > q[:, 0].min() - SEAM_REACH) & (xs < q[:, 0].max() + SEAM_REACH)
                              & (ys > q[:, 1].min() - SEAM_REACH) & (ys < q[:, 1].max() + SEAM_REACH))
        for k in range(0, len(near), chunk):
            at = near[k:k + chunk]
            r2 = (xs[at, None] - q[None, :, 0]) ** 2 + (ys[at, None] - q[None, :, 1]) ** 2
            w = 1.0 / (r2 + 4.0) ** 1.5
            t = np.clip(1.0 - np.sqrt(r2.min(axis=1)) / SEAM_REACH, 0, 1)
            out[at] = (w @ d) / w.sum(axis=1) * t * t * (3 - 2 * t)
        return out
    return add


def forest_mask(img: Image.Image, x0, y0, size, xs, ys) -> np.ndarray:
    """0..1 per point: forest in the photo around it (dark green, averaged over ~3 pixels' worth
    of 10 m), so a lone tree or a dark roof does not lift the ground."""
    from PIL import ImageFilter
    a = np.asarray(img.convert("RGB").filter(ImageFilter.BoxBlur(max(1, img.width // 128))), np.float32) / 255
    lum = a @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    m = np.clip((a[..., 1] - a[..., 0]) / 0.03, 0, 1) * np.clip((0.30 - lum) / 0.07, 0, 1) \
        * np.clip((a[..., 1] - a[..., 2]) / 0.02 + 0.5, 0, 1)
    h, w = m.shape
    px = np.clip(((np.asarray(xs) - x0) / size * w).astype(int), 0, w - 1)
    py = np.clip(((y0 + size - np.asarray(ys)) / size * h).astype(int), 0, h - 1)
    return m[py, px]


def _border_distance(xs, ys, bx, by, chunk=20000):
    """Distance of each point to the nearest border point of the detailed terrain."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    if not len(bx):
        return np.full(len(xs), np.inf)
    out = np.empty(len(xs))
    for c in range(0, len(xs), chunk):
        dx = xs[c:c + chunk, None] - bx[None, :]
        dy = ys[c:c + chunk, None] - by[None, :]
        out[c:c + chunk] = np.sqrt((dx * dx + dy * dy).min(axis=1))
    return out


def haze(img: Image.Image) -> Image.Image:
    """Aerial perspective for the far ring (desaturated, a little sky colour blended in)."""
    a = np.asarray(img.convert("RGB")).astype(np.float32) / 255
    lum = a @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    a = a + (lum[..., None] - a) * HAZE_DESAT
    a = a * (1 - HAZE_MIX) + np.array(HAZE, np.float32) * HAZE_MIX
    return Image.fromarray(np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8))


def _ground_edge(ground, x, y):
    """Detailed terrain height at (x, y), also exactly on a tile border (the sampler picks the tile
    to the north-east, which may not be part of the track)."""
    for dx, dy in ((0, 0), (-0.01, 0), (0, -0.01), (-0.01, -0.01)):
        g = ground(x + dx, y + dy)
        if g is not None:
            return float(g)
    return np.nan
