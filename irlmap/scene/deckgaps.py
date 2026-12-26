"""Small pits in the surface of a bridge.

Where carriageways, ramps and tram decks of one bridge end or part, a few square metres between them stayed open
down to the street below, with a parapet all round: a concrete box in the middle of the lanes (user feedback).

close(...)    every pit up to AREA that is enclosed by asphalt at one level gets asphalt, and the bridge concrete
              in it, at its rim or in the middle of a carriageway goes down under the surface"""

from __future__ import annotations

import numpy as np

from .. import native
from ..geo import TILE
from .pockets import SINK, _grow, label

CELL = 0.25        # m
MARGIN = 12.0      # m looked at beyond the tile
AREA = 30.0        # m2: a larger opening is a real one
WIDE = 13          # cells: pits up to twice this wide are found
DEEP = 0.5         # m
SPREAD = 0.9       # m: the asphalt round a pit lies at one level
RIM = 3            # cells round a pit without a parapet
INNER = 3          # cells of asphalt all round: the middle of a carriageway
OVER = 1.7         # m over the surface: higher concrete is another deck


def _slide(a, r, f):
    """f = np.maximum / np.minimum over a square of +-r cells."""
    for ax in (0, 1):
        n = 2 * r + 1
        p = np.pad(a, [(r, r) if k == ax else (0, 0) for k in (0, 1)], mode="edge")
        w = 1
        while w < n:
            s = min(w, n - w)
            i, j = [slice(None)] * 2, [slice(None)] * 2
            i[ax], j[ax] = slice(None, -s), slice(s, None)
            p = f(p[tuple(i)], p[tuple(j)])
            w += s
        a = p
    return a


def pits(Z, drive):
    """Z: height of whatever is seen from above, drive: is it asphalt. Returns (labels, [label numbers]) of the
    pits enclosed by asphalt."""
    H = np.where(np.isfinite(Z), Z, -1e4)
    rim = _slide(_slide(H, WIDE, np.maximum), WIDE, np.minimum)
    low = rim - H > DEEP
    lab, m = label(low)
    good = []
    if not m:
        return lab, good
    size = np.bincount(lab.ravel(), minlength=m + 1)
    edge = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])).tolist())
    for c in range(1, m + 1):
        if c in edge or not 3 <= size[c] <= AREA / CELL ** 2:
            continue
        ys, xs = np.nonzero(lab == c)
        a, b = slice(max(ys.min() - 2, 0), ys.max() + 3), slice(max(xs.min() - 2, 0), xs.max() + 3)
        hole = lab[a, b] == c
        ring = _grow(hole) & ~hole
        if drive[a, b][ring].mean() > 0.9 and np.ptp(H[a, b][ring]) < SPREAD:
            good.append(c)
    return lab, good


def _patch(Z, hole, x, y):
    """Triangles over the cells of hole, heights carried over from round it, and the heights."""
    ring = _grow(_grow(hole)) & ~hole
    top = np.median(Z[_grow(hole) & ~hole])
    rim = ring & (np.abs(np.where(np.isfinite(Z), Z, -1e4) - top) < SPREAD)
    known = hole | rim
    z = np.where(rim, Z, Z[rim].mean())
    for _ in range(400):
        s, w = np.zeros_like(z), np.zeros_like(z)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            kn = np.roll(known, (dy, dx), (0, 1))
            s += np.where(kn, np.roll(z, (dy, dx), (0, 1)), 0.0)
            w += kn
        new = np.where(hole, s / np.maximum(w, 1), z)
        move = np.abs(new - z)[hole].max()
        z = new
        if move < 2e-4:
            break
    z = np.where(hole, z, z - SINK)
    sq = known[:-1, :-1] & known[1:, :-1] & known[:-1, 1:] & known[1:, 1:]
    sq &= hole[:-1, :-1] | hole[1:, :-1] | hole[:-1, 1:] | hole[1:, 1:]
    yy, xx = np.nonzero(sq)
    V = np.dstack([np.broadcast_to(x, z.shape), np.broadcast_to(y[:, None], z.shape), z])
    p00, p01, p11, p10 = V[yy, xx], V[yy, xx + 1], V[yy + 1, xx + 1], V[yy + 1, xx]
    return np.concatenate([np.stack([p00, p01, p11], axis=1), np.stack([p00, p11, p10], axis=1)]), z


def close(roads, road, ground, concrete, log=print):
    """road: triangles (n, 3, 3) of all asphalt, ground: terrain, footways and islands; concrete: mesh parts of
    the bridges (changed). Returns the new asphalt triangles."""
    out, count, area, sunk = [], 0, 0.0, 0
    decks = [r for r in roads if r.bridge and r.z is not None]
    if native.lib is None or not decks or not len(road):
        return np.zeros((0, 3, 3))
    P = np.concatenate([r.pts for r in decks])
    tiles = np.unique(np.floor(np.concatenate([P + d for d in ((0, 0), (8, 8), (8, -8), (-8, 8), (-8, -8))]) / TILE)
                      .astype(int), axis=0)
    o = np.r_[road[:, 0, :2].mean(axis=0), 0.0]
    both = np.concatenate([road, ground]) if len(ground) else road
    bvh = native.Bvh(both - o)
    top = float(both[..., 2].max()) + 5.0
    parts = [(p, np.asarray(p.positions, float)) for p in concrete if len(p.positions)]
    tri = [np.asarray(p.indices, int).reshape(-1, 3) for p, _ in parts]
    gone = [np.zeros(len(t), bool) for t in tri]
    n = int(round((TILE + 2 * MARGIN) / CELL))
    k = (np.arange(n) + 0.5) * CELL - MARGIN
    for i, j in tiles.tolist():
        x, y = i * TILE + k, j * TILE + k
        q = np.column_stack([np.tile(x, n), np.repeat(y, n), np.full(n * n, top)]) - o
        t, h, _ = bvh.cast(q, (0, 0, -1), 1e5)
        Z = np.where(h >= 0, top - t, np.nan).reshape(n, n)
        drive = ((h >= 0) & (h < len(road))).reshape(n, n)
        lab, good = pits(Z, drive)
        free = np.zeros((n, n), bool)                     # no concrete over the asphalt here
        S = np.where(np.isfinite(Z), Z, -1e4)
        for c in good:
            ys, xs = np.nonzero(lab == c)
            a, b = slice(max(ys.min() - 5, 0), ys.max() + 6), slice(max(xs.min() - 5, 0), xs.max() + 6)
            hole = lab[a, b] == c
            T, z = _patch(Z[a, b], hole, x[b], y[a])
            S[a, b] = np.where(hole, z, S[a, b])
            near = hole
            for _ in range(RIM):
                near = _grow(near)
            free[a, b] |= near
            if 0 <= x[xs].mean() - i * TILE < TILE and 0 <= y[ys].mean() - j * TILE < TILE:   # (else: the neighbour's)
                out.append(T)
                count += 1
                area += float(hole.sum()) * CELL * CELL
        # asphalt at one level all round
        solid = drive | np.isin(lab, good)
        free |= (_slide(solid.astype(np.int8), INNER, np.minimum) > 0) & (
            _slide(S, INNER, np.maximum) - _slide(S, INNER, np.minimum) < 0.35)
        for (p, V), I, off in zip(parts, tri, gone):
            g = np.floor((V[:, :2] - (x[0] - CELL / 2, y[0] - CELL / 2)) / CELL).astype(int)
            m = np.flatnonzero((V[:, 0] >= i * TILE) & (V[:, 0] < (i + 1) * TILE) & (V[:, 1] >= j * TILE)
                               & (V[:, 1] < (j + 1) * TILE))
            if not len(m):
                continue
            s = S[g[m, 1], g[m, 0]]
            up = free[g[m, 1], g[m, 0]] & (V[m, 2] > s - 0.04) & (V[m, 2] < s + OVER)
            V[m[up], 2] = s[up] - 0.05
            sunk += int(up.sum())
            # what still lies on the asphalt or stands in it (a sheet between points outside)
            C = V[I].mean(axis=1)
            m = np.flatnonzero((C[:, 0] >= i * TILE) & (C[:, 0] < (i + 1) * TILE) & (C[:, 1] >= j * TILE)
                               & (C[:, 1] < (j + 1) * TILE))
            if not len(m):
                continue
            c = np.floor((C[m, :2] - (x[0] - CELL / 2, y[0] - CELL / 2)) / CELL).astype(int)
            h = C[m, 2] - S[c[:, 1], c[:, 0]]
            sheet = solid[c[:, 1], c[:, 0]] & (np.ptp(V[I[m]][..., 2], axis=1) < 0.12) & (h > -0.02) & (h < 0.16)
            off[m[sheet | (free[c[:, 1], c[:, 0]] & (h > 0.0) & (h < OVER))]] = True
    for (p, V), I, off in zip(parts, tri, gone):
        p.positions = [tuple(v) for v in V.tolist()]
        if off.any():
            p.indices = [tuple(t) for t in I[~off].tolist()]
    if count or sunk:
        log(f"Bridges: {count} small pits between the carriageways of a deck closed ({area:.0f} m²), {sunk} points of "
            "concrete in the lanes lowered under the asphalt")
    return np.concatenate(out) if out else np.zeros((0, 3, 3))
