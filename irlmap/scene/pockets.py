"""Small holes in the asphalt: ground that shows through between carriageways and squares.

Where ribbons end or part, a few square metres of terrain (the aerial photo) stay visible in the middle of a
junction. Every piece of visible ground up to AREA that is enclosed by road surfaces only (no kerb, verge, wall
or island touches it) is paved, its height carried over from the asphalt around it."""

from __future__ import annotations

import numpy as np

from .. import native
from ..geo import TILE

CELL = 0.25         # m
MARGIN = 10.0       # m looked at beyond the tile
AREA = 20.0         # m2: larger pieces are real green
SPREAD = 0.8        # m: the asphalt around a pocket lies at one level
SINK = 0.008        # m the patch runs under the asphalt around it
NEAR = 1.2          # m: surfaces further from the ground belong to another level


def label(mask):
    """Connected parts (4 neighbours) of a mask: (labels from 1, count)."""
    h, w = mask.shape
    m = np.zeros((h, w + 2), np.int8)
    m[:, 1:-1] = mask
    d = np.diff(m, axis=1)
    r0, a = np.nonzero(d == 1)
    _, b = np.nonzero(d == -1)
    n = len(a)
    if not n:
        return np.zeros((h, w), int), 0
    # runs of neighbouring rows that overlap
    lo = np.searchsorted(r0 * (w + 1) + b, (r0 + 1) * (w + 1) + a, side="right")       # first run below ending after a
    hi = np.searchsorted(r0 * (w + 1) + a, (r0 + 1) * (w + 1) + b, side="left")
    cnt = np.maximum(hi - lo, 0)
    u = np.repeat(np.arange(n), cnt)
    v = np.repeat(lo, cnt) + np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    p = np.arange(n)
    while True:
        q = p.copy()
        np.minimum.at(q, p[u], p[v])
        np.minimum.at(q, p[v], p[u])
        while (q[q] != q).any():
            q = q[q]
        if (q == p).all():
            break
        p = q
    _, ids = np.unique(p, return_inverse=True)
    out = np.zeros((h, w), int)
    ln = b - a
    pos = np.repeat(r0 * w + a, ln) + np.arange(ln.sum()) - np.repeat(np.cumsum(ln) - ln, ln)
    out.ravel()[pos] = np.repeat(ids + 1, ln)
    return out, int(ids.max()) + 1


def _grow(m):
    g = m.copy()
    g[1:] |= m[:-1]
    g[:-1] |= m[1:]
    g2 = g.copy()
    g2[:, 1:] |= g[:, :-1]
    g2[:, :-1] |= g[:, 1:]
    return g2


def fill(tile_ids, road, ground, kit):
    """road, ground, kit: triangles (n, 3, 3) of the asphalt, the terrain and everything raised or planted
    beside it. Returns (patch triangles, number of pockets, their area)."""
    none = np.zeros((0, 3, 3))
    if native.lib is None or not len(road) or not len(ground):
        return none, 0, 0.0
    o = np.r_[road[:, 0, :2].mean(axis=0), 0.0]
    kit = kit if len(kit) else none
    bg = native.Bvh(ground - o)
    bs = native.Bvh(np.concatenate([road, kit]) - o, np.r_[np.full(len(road), 1), np.full(len(kit), 2)].astype(np.uint8))
    top = float(ground[..., 2].max()) + 5.0
    out, count, area = [], 0, 0.0
    n = int(round((TILE + 2 * MARGIN) / CELL))
    k = (np.arange(n) + 0.5) * CELL - MARGIN
    for i, j in sorted(tile_ids):
        x, y = i * TILE + k, j * TILE + k
        q = np.column_stack([np.tile(x, n), np.repeat(y, n), np.full(n * n, top)]) - o
        t, g, _ = bg.cast(q, (0, 0, -1), 1e5)
        zg = np.where(g >= 0, top - t, np.nan)
        q[:, 2] = np.where(g >= 0, zg, 0.0) + NEAR
        tr, r, _ = bs.cast(q, (0, 0, -1), 2 * NEAR, want=1)
        tk, kk, _ = bs.cast(q, (0, 0, -1), 2 * NEAR, want=2)
        zr = np.where((r >= 0) & (g >= 0), zg + NEAR - tr, np.nan).reshape(n, n)
        seen = (g >= 0).reshape(n, n) & ~(zr > zg.reshape(n, n))              # the ground is on top of the asphalt
        other = ((kk >= 0) & ((r < 0) | (tk < tr))).reshape(n, n) | (g < 0).reshape(n, n)
        lab, m = label(seen & ~other)
        if not m:
            continue
        size = np.bincount(lab.ravel(), minlength=m + 1) * CELL * CELL
        bad = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1], lab[_grow(other)]]))
        size[bad] = 1e9
        size[0] = 1e9
        for c in np.flatnonzero((size <= AREA) & (size >= 3 * CELL * CELL)):
            ys, xs = np.nonzero(lab == c)
            if not (0 <= x[xs].mean() - i * TILE < TILE and 0 <= y[ys].mean() - j * TILE < TILE):
                continue                                     # (the neighbour tile does it)
            a, b, a2, b2 = max(ys.min() - 3, 0), max(xs.min() - 3, 0), ys.max() + 4, xs.max() + 4
            hole, z = lab[a:a2, b:b2] == c, zr[a:a2, b:b2].copy()
            ring = _grow(_grow(hole)) & ~hole
            rim = ring & np.isfinite(z)
            if rim.sum() < 4 or np.ptp(z[rim]) > SPREAD:
                continue
            z[hole] = z[rim].mean()
            known = np.isfinite(z)
            for _ in range(300):                                 # heights carried over from the rim
                s = np.zeros_like(z)
                w = np.zeros_like(z)
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    zz, kn = np.roll(z, (dy, dx), (0, 1)), np.roll(known, (dy, dx), (0, 1))
                    s += np.where(kn, zz, 0.0)
                    w += kn
                new = np.where(hole, s / np.maximum(w, 1), z)
                move = np.abs(new[hole] - z[hole]).max()
                z = new
                if move < 2e-4:
                    break
            z = np.where(hole, z, z - SINK)
            use = hole | rim
            sq = use[:-1, :-1] & use[1:, :-1] & use[:-1, 1:] & use[1:, 1:]
            sq &= hole[:-1, :-1] | hole[1:, :-1] | hole[:-1, 1:] | hole[1:, 1:]
            yy, xx = np.nonzero(sq)
            V = np.dstack([np.broadcast_to(x[b:b2], z.shape), np.broadcast_to(y[a:a2, None], z.shape), z])
            p00, p01, p11, p10 = V[yy, xx], V[yy, xx + 1], V[yy + 1, xx + 1], V[yy + 1, xx]
            out += [np.stack([p00, p01, p11], axis=1), np.stack([p00, p11, p10], axis=1)]
            count += 1
            area += float(hole.sum()) * CELL * CELL
    return (np.concatenate(out) if out else none), count, area
