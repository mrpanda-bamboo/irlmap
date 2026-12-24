"""Holes in or beside the roads of a finished track: places where a driver looks into a pit or through
the world.

Rasterises the top drivable surface (1ROAD_/1GRAVEL_, kerbs and footways included: they close the gap
to the houses) and the top of everything else that is solid ground (terrain tiles, paving, bridge
structures) to a CELL grid. A cell counts as a hole when it lies within REACH of a drivable cell, has
no drivable surface itself, and its ground is more than DROP below the drivable surface next to it,
or there is no ground at all. Cells under a higher deck are judged at the deck's own level only.
Holes are grouped into spots (connected cells) with their size, depth and place.

usage: py tools/hole_check.py <track id> [min_area=1.0] [drop=0.6]
       x = east, y = north (track local frame, as probe_spot uses)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from on_road_check import TRACKS, _meshes  # noqa: E402

CELL = 0.5
REACH = 1.5      # m beside a drivable surface that is checked
DROP = 0.6       # m: deeper than this below the road next to it is a hole


def _raster(tris, x0, y0, nx, ny):
    """Top height per cell centre of a set of triangles (n, 3, 3), -inf where none."""
    top = np.full((ny, nx), -np.inf)
    if not len(tris):
        return top
    lo = np.floor((tris[:, :, :2].min(1) - (x0, y0)) / CELL - 0.5).astype(int)
    hi = np.ceil((tris[:, :, :2].max(1) - (x0, y0)) / CELL - 0.5).astype(int)
    lo = np.clip(lo, 0, [nx - 1, ny - 1])
    hi = np.clip(hi, 0, [nx - 1, ny - 1])
    for k in range(len(tris)):
        a, b, c = tris[k]
        ix = np.arange(lo[k, 0], hi[k, 0] + 1)
        iy = np.arange(lo[k, 1], hi[k, 1] + 1)
        if not len(ix) or not len(iy):
            continue
        X, Y = np.meshgrid(x0 + (ix + 0.5) * CELL, y0 + (iy + 0.5) * CELL)
        v0, v1 = b[:2] - a[:2], c[:2] - a[:2]
        den = v0[0] * v1[1] - v1[0] * v0[1]
        if abs(den) < 1e-12:
            continue
        px, py = X - a[0], Y - a[1]
        u = (px * v1[1] - v1[0] * py) / den
        v = (v0[0] * py - px * v0[1]) / den
        m = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
        if not m.any():
            continue
        z = a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2])
        sub = top[iy[0]:iy[-1] + 1, ix[0]:ix[-1] + 1]
        np.maximum(sub, np.where(m, z, -np.inf), out=sub)
    return top


def main():
    a = sys.argv[1:]
    if not a:
        print(__doc__)
        return
    track = TRACKS / a[0]
    min_area = float(a[1]) if len(a) > 1 else 1.0
    drop = float(a[2]) if len(a) > 2 else DROP
    road, ground = [], []
    for f, name, mat, T in _meshes(track):
        if name.startswith(("mid_", "lod_")) or "skirt" in name:
            continue
        if name.startswith(("1ROAD_", "1GRAVEL_")):
            n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
            flat = np.abs(n[:, 2]) > 0.6 * np.linalg.norm(n, axis=1) + 1e-12
            road.append(T[flat])
        elif name.startswith(("1GROUND_", "1WALL_bridge", "1WALL_b")) or "paved" in name:
            ground.append(T)
    road = np.concatenate(road)
    ground = np.concatenate(ground) if ground else np.zeros((0, 3, 3))
    lo = road[:, :, :2].min(axis=(0, 1)) - 5
    hi = road[:, :, :2].max(axis=(0, 1)) + 5
    nx, ny = (np.ceil((hi - lo) / CELL)).astype(int)
    print(f"grid {nx} x {ny} cells, {len(road)} road / {len(ground)} ground triangles", flush=True)
    zr = _raster(road, lo[0], lo[1], nx, ny)
    zg = _raster(ground, lo[0], lo[1], nx, ny)
    has = np.isfinite(zr)
    # road height next to each cell: max over a (2 REACH) window of road cells
    k = int(round(REACH / CELL))
    near = np.full_like(zr, -np.inf)
    for dy in range(-k, k + 1):
        for dx in range(-k, k + 1):
            sh = np.full_like(zr, -np.inf)
            ys = slice(max(dy, 0), ny + min(dy, 0))
            yd = slice(max(-dy, 0), ny + min(-dy, 0))
            xs = slice(max(dx, 0), nx + min(dx, 0))
            xd = slice(max(-dx, 0), nx + min(-dx, 0))
            sh[yd, xd] = zr[ys, xs]
            near = np.maximum(near, sh)
    cand = ~has & np.isfinite(near)

    def shifted(arr, dy, dx, fill):
        out = np.full_like(arr, fill)
        ys, yd = slice(max(dy, 0), ny + min(dy, 0)), slice(max(-dy, 0), ny + min(-dy, 0))
        xs, xd = slice(max(dx, 0), nx + min(dx, 0)), slice(max(-dx, 0), nx + min(-dx, 0))
        out[yd, xd] = arr[ys, xs]
        return out
    # a GAP: going both ways along one of 4 directions the FIRST drivable cell within REACH lies at the
    # same level on both sides (< 0.4 m apart: not two roads at two levels) and the ground in between is
    # more than `drop` below both. An EDGE pit: road on one side only, ground below it by more than
    # `drop` + 0.4 (a ditch or pit right at the edge; void beyond a deck's parapet is normal and skipped).
    gap = np.zeros_like(has)
    gz = np.where(np.isfinite(zg), zg, -1e9)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        za = np.full_like(zr, np.nan)
        zb = np.full_like(zr, np.nan)
        for s_ in range(k, 0, -1):          # (nearest last: it wins)
            ra = shifted(zr, dy * s_, dx * s_, -np.inf)
            rb = shifted(zr, -dy * s_, -dx * s_, -np.inf)
            za = np.where(np.isfinite(ra), ra, za)
            zb = np.where(np.isfinite(rb), rb, zb)
        both = np.isfinite(za) & np.isfinite(zb)
        lvl = np.where(both, np.minimum(za, zb), np.inf)
        gap |= cand & both & (np.abs(za - zb) < 0.4) & (gz < lvl - drop)
    near1 = np.full_like(zr, np.nan)
    for s_ in range(k, 0, -1):
        for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            r_ = shifted(zr, dy * s_, dx * s_, -np.inf)
            near1 = np.where(np.isfinite(r_), r_, near1)
    edge = cand & ~gap & np.isfinite(zg) & np.isfinite(near1) & (zg < near1 - drop - 0.4)
    print(f"gap cells {int(gap.sum())} ({gap.sum() * CELL * CELL:.0f} m2), edge pit cells {int(edge.sum())} "
          f"({edge.sum() * CELL * CELL:.0f} m2)")
    hole = gap | edge
    # connected spots
    from collections import deque
    seen = np.zeros_like(hole)
    spots = []
    for y0, x0 in zip(*np.nonzero(hole)):
        if seen[y0, x0]:
            continue
        q = deque([(y0, x0)])
        seen[y0, x0] = True
        cells = []
        while q:
            y, x = q.popleft()
            cells.append((y, x))
            for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= yy < ny and 0 <= xx < nx and hole[yy, xx] and not seen[yy, xx]:
                    seen[yy, xx] = True
                    q.append((yy, xx))
        c = np.array(cells)
        area = len(c) * CELL * CELL
        if area < min_area:
            continue
        depth = near[c[:, 0], c[:, 1]] - np.where(np.isfinite(zg[c[:, 0], c[:, 1]]), zg[c[:, 0], c[:, 1]], -1e9)
        cx, cy = lo[0] + (c[:, 1].mean() + 0.5) * CELL, lo[1] + (c[:, 0].mean() + 0.5) * CELL
        kind = "gap" if gap[c[:, 0], c[:, 1]].any() else "edge"
        spots.append((area, cx, cy, float(np.median(np.minimum(depth, 99))),
                      float(near[c[:, 0], c[:, 1]].max()), kind))
    spots.sort(reverse=True)
    print(f"{len(spots)} holes >= {min_area} m2 beside drivable surfaces, total {sum(s[0] for s in spots):.0f} m2")
    for area, x, y, dep, z, kind in spots[:60]:
        print(f"({x:8.1f}, {y:8.1f}) road z {z:7.2f}  {area:6.1f} m2  depth {dep:5.2f}  {kind}")


if __name__ == "__main__":
    main()
