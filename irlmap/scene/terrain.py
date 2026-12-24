"""Terrain as 128 m mesh tiles with road-aware heights.

Tiles that carry a road use a 1 m grid, the others 2 m, plus an 8 m version
for distant rendering. Heights come from swissALTI3D 0.5 m; under each road
the ground is pulled just below the road surface mesh and blended back into
the natural slope over a short shoulder. Edges towards coarser neighbours are
snapped to the coarse spacing, so tiles meet without cracks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import parallel
from ..geo import TILE
from ..sources import imagery
from . import roads as roads_mod

LOD_STEP = 8.0


@dataclass
class TerrainTile:
    i: int
    j: int
    res: float
    positions: np.ndarray   # (n, 3) local, z up
    normals: np.ndarray
    uvs: np.ndarray         # (n, 2) 0..1 over the tile, v = 0 at the north edge
    indices: np.ndarray     # (m, 3)
    lod: tuple | None = None
    has_road: bool = False
    mid: tuple | None = None     # (positions, normals, uvs, indices) of the middle distance level


class HeightField:
    def __init__(self, dem, roads, index):
        self.dem, self.roads, self.index = dem, roads, index
        self.islands = roads_mod.islands(roads) if roads else []
        self.water = None            # scene.water.Water: river and lake beds are cut in

    def __call__(self, x, y):
        z = self.dem.sample(x, y)
        if np.isnan(z).any():
            ok = ~np.isnan(z)
            z = np.where(ok, z, np.nanmean(z) if ok.any() else 0.0)
        w = None
        if self.roads:
            w, target = roads_mod.ground_influence(self.roads, self.index, x, y)
            z = z + w * (target - z)
        for c, rin, (a, b, cc) in self.islands:      # under a roundabout island: below its flat top
            inside = np.hypot(x - c[0], y - c[1]) < rin + 0.5
            if inside.any():
                z = np.where(inside, np.minimum(z, a + b * x + cc * y - 0.08), z)
        if self.water is not None:
            z = self.water.lower(x, y, z, hold=w)
        return z


SHOULDER = 3.0  # same blend width as roads.ground_influence


def road_tiles(region, index) -> set:
    """Tiles touched by any carriageway, its skirt or shoulder get the fine 1 m grid
    (a coarse neighbour would otherwise bend the terrain up into the road at the tile edge)."""
    out = set()
    for (i, j) in region.tiles:
        x0, y0, x1, y1 = i * TILE, j * TILE, (i + 1) * TILE, (j + 1) * TILE
        for ri, si in index.near(x0, y0, x1, y1):
            r = index.roads[ri]
            reach = r.hw + roads_mod.SKIRT + SHOULDER
            lo = np.minimum(r.pts[si], r.pts[si + 1]) - reach
            hi = np.maximum(r.pts[si], r.pts[si + 1]) + reach
            if lo[0] < x1 and hi[0] > x0 and lo[1] < y1 and hi[1] > y0:
                out.add((i, j))
                break
    return out


ROUTE_FINE = 150.0   # road maps: every road tile this close to the route keeps the 1 m grid
FINE_PRIORITY = 4    # farther out only real streets do (residential and up); lanes/tracks get 2 m


def fine_tiles(region, index, tiles_with_roads) -> set:
    """Road tiles that get the 1 m grid. Area maps: all of them. Road maps: those near the route
    plus those with a real street; a farm lane 200 m off the route is only ever seen from afar,
    and its 1 m tiles made up most of the track size."""
    if region.route is None:
        return set(tiles_with_roads)
    from ..geo import polyline_distance
    keys = sorted(tiles_with_roads)
    if not keys:
        return set()
    centres = (np.array(keys, float) + 0.5) * TILE
    near = polyline_distance(centres, region.route) < ROUTE_FINE + TILE * 0.71
    out = {k for k, n in zip(keys, near) if n}
    for k in keys:
        if k in out:
            continue
        i, j = k
        x0, y0, x1, y1 = i * TILE, j * TILE, (i + 1) * TILE, (j + 1) * TILE
        for ri, si in index.near(x0, y0, x1, y1):
            r = index.roads[ri]
            if r.priority < FINE_PRIORITY and not r.on_route:
                continue
            reach = r.hw + roads_mod.SKIRT + SHOULDER
            lo = np.minimum(r.pts[si], r.pts[si + 1]) - reach
            hi = np.maximum(r.pts[si], r.pts[si + 1]) + reach
            if lo[0] < x1 and hi[0] > x0 and lo[1] < y1 and hi[1] > y0:
                out.add(k)
                break
    return out


def _grid(i, j, res, hf, neighbour_res):
    n = int(round(TILE / res))
    x0, y0 = i * TILE, j * TILE
    # One extra ring of samples so normals match across tile borders.
    c = np.arange(-1, n + 2) * res
    gx, gy = np.meshgrid(x0 + c, y0 + c)                # [row = y, col = x]
    z = hf(gx, gy)
    core = z[1:-1, 1:-1].copy()
    # Snap edges towards coarser neighbours (linear between their vertices).
    for side, nres in neighbour_res.items():
        if nres is None or nres <= res:
            continue
        k = int(round(nres / res))
        line = {"W": core[:, 0], "E": core[:, -1], "S": core[0, :], "N": core[-1, :]}[side]
        idx = np.arange(len(line))
        anchors = idx[::k]
        snapped = np.interp(idx, anchors, line[anchors])
        if side == "W":
            core[:, 0] = snapped
        elif side == "E":
            core[:, -1] = snapped
        elif side == "S":
            core[0, :] = snapped
        else:
            core[-1, :] = snapped
    z[1:-1, 1:-1] = core
    dzdx = (z[1:-1, 2:] - z[1:-1, :-2]) / (2 * res)
    dzdy = (z[2:, 1:-1] - z[:-2, 1:-1]) / (2 * res)
    nrm = np.dstack([-dzdx, -dzdy, np.ones_like(dzdx)])
    nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    X, Y = gx[1:-1, 1:-1], gy[1:-1, 1:-1]
    pos = np.column_stack([X.ravel(), Y.ravel(), core.ravel()])
    k = 1 - 2 * imagery.PAD          # the texture's border holds the neighbouring photo
    uv = np.column_stack([(imagery.PAD + k * (X - x0) / TILE).ravel(),
                          (imagery.PAD + k * (1.0 - (Y - y0) / TILE)).ravel()])
    m = n + 1
    r, cc = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    a = (r * m + cc).ravel()
    b, cidx, d = a + 1, a + m, a + m + 1
    # Alternate the diagonal for a less directional look; all triangles counter-clockwise from above.
    flip = ((r + cc) % 2 == 0).ravel()[:, None]
    t1 = np.where(flip, np.column_stack([a, b, d]), np.column_stack([a, b, cidx]))
    t2 = np.where(flip, np.column_stack([a, d, cidx]), np.column_stack([b, d, cidx]))
    return pos, nrm.reshape(-1, 3), uv, np.vstack([t1, t2])


def _tri_grid(m):
    """Triangles of an m x m vertex grid (same diagonals as _grid)."""
    n = m - 1
    r, cc = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    a = (r * m + cc).ravel()
    b, cidx, d = a + 1, a + m, a + m + 1
    flip = ((r + cc) % 2 == 0).ravel()[:, None]
    t1 = np.where(flip, np.column_stack([a, b, d]), np.column_stack([a, b, cidx]))
    t2 = np.where(flip, np.column_stack([a, d, cidx]), np.column_stack([b, d, cidx]))
    return np.vstack([t1, t2])


def lod_of(tile, step, skirt=3.0):
    """A coarser level of a FINISHED tile: every k-th vertex of its grid (so it keeps the road
    flattening and clearing that sit on those vertices) and a skirt hanging down from the border,
    which closes the cracks between neighbours drawn at different levels (they were up to 8 m)."""
    m = int(round(np.sqrt(len(tile.positions))))
    k = max(1, int(round(step / tile.res)))
    sel = np.arange(0, m, k)
    if sel[-1] != m - 1:
        sel = np.r_[sel, m - 1]
    ii = (sel[:, None] * m + sel[None, :]).ravel()
    P, N, U = tile.positions[ii].copy(), tile.normals[ii].copy(), tile.uvs[ii].copy()
    q = len(sel)
    idx = _tri_grid(q)
    ring = np.r_[np.arange(q), np.arange(1, q) * q + q - 1, (q - 1) * q + np.arange(q - 2, -1, -1),
                 np.arange(q - 2, 0, -1) * q]
    base = len(P)
    low = P[ring].copy()
    low[:, 2] -= skirt
    P = np.vstack([P, low])
    N = np.vstack([N, N[ring]])
    U = np.vstack([U, U[ring]])
    a, b = ring, np.roll(ring, -1)
    la, lb = base + np.arange(len(ring)), base + np.roll(np.arange(len(ring)), -1)
    quads = np.vstack([np.column_stack([a, la, lb]), np.column_stack([a, lb, b])])
    idx = np.vstack([idx, quads, quads[:, [0, 2, 1]]])     # both sides
    return P, N, U, idx, base


def _tile(shared, ij):
    """One terrain tile (runs in a worker process, see parallel.pmap_shared)."""
    hf, res, roads_tiles = shared
    i, j = ij
    nb = {"W": res.get((i - 1, j)), "E": res.get((i + 1, j)),
          "S": res.get((i, j - 1)), "N": res.get((i, j + 1))}
    pos, nrm, uv, idx = _grid(i, j, res[(i, j)], hf, nb)
    lod = _grid(i, j, LOD_STEP, hf, {})
    return TerrainTile(i, j, res[(i, j)], pos, nrm, uv, idx, lod, (i, j) in roads_tiles)


def build_tiles(region, hf, roads_tiles, progress=None):
    res = {t: (1.0 if t in roads_tiles else 2.0) for t in region.tiles}
    return parallel.pmap_shared(_tile, (hf, res, set(roads_tiles)), sorted(region.tiles), progress)
