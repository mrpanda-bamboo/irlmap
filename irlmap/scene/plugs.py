"""The last look down on the finished scene: where a hand-wide slit between two meshes shows nothing at all (the void
under the world, seen as a blue line beside a tunnel portal), a concrete bottom with sides is put under it.

close(...)    adds them to a drawn-only mesh; returns their number"""

from __future__ import annotations

import numpy as np

from .. import native

CELL = 0.2         # m
BLOCK = 3.0        # m: squares looked at ...
REACH = 5          # ... up to this many beside a road triangle
AREA = 12.0        # m2: a larger void is the edge of the map
GROW = 2           # cells a bottom reaches under its neighbours
SINK = 0.04        # m under them
MAT = "pave_concrete"


def voids(tris, road):
    """[cells (n, 2)] of every small spot near a road without any surface, and look(xy) -> height (nan: nothing)."""
    base = np.r_[tris[0, 0, :2], 0.0]
    bvh = native.Bvh((tris - base).astype(np.float32), np.ones(len(tris), np.uint8))

    def look(xy):
        t, hit, _ = bvh.cast(np.column_stack([xy, np.full(len(xy), 5000.0)]) - base, (0, 0, -1), 6000.0)
        return np.where(hit >= 0, 5000.0 - t, np.nan)
    b = np.unique(np.floor(road.reshape(-1, 3)[:, :2] / BLOCK).astype(np.int64), axis=0)
    r = np.arange(-REACH, REACH + 1)
    b = np.unique((b[:, None] + np.stack(np.meshgrid(r, r), axis=-1).reshape(-1, 2)).reshape(-1, 2), axis=0)
    n = int(round(BLOCK / CELL))
    g = np.stack(np.meshgrid(np.arange(n), np.arange(n)), axis=-1).reshape(-1, 2)
    empty, void = [], set()          # (void: whole squares of nothing, beyond the edge of the map)
    for a in range(0, len(b), 20000):
        k = b[a:a + 20000, None] * n + g
        gone = np.isnan(look((k.reshape(-1, 2) + 0.5) * CELL)).reshape(k.shape[:2])
        whole = gone.all(axis=1)
        void.update(map(tuple, b[a:a + 20000][whole].tolist()))
        empty.append(k[~whole][gone[~whole]])
    left = set(map(tuple, np.concatenate(empty).tolist())) if empty else set()
    out = []
    while left:
        stack = [left.pop()]
        spot, edge = list(stack), False
        while stack:
            x, y = stack.pop()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    q = (x + dx, y + dy)
                    if q in left:
                        left.remove(q)
                        stack.append(q)
                        spot.append(q)
                    elif (q[0] // n, q[1] // n) in void:
                        edge = True
        if not edge and len(spot) * CELL ** 2 <= AREA:
            out.append(np.array(spot))
    return out, look


def close(mesh, tris, road, log=print) -> int:
    if native.lib is None or not len(tris) or not len(road):
        return 0
    spots, look = voids(np.asarray(tris, float), np.asarray(road, float))
    d = np.arange(-GROW, GROW + 1)
    square = np.stack(np.meshgrid(d, d), axis=-1).reshape(-1, 2)
    part, done, area = None, 0, 0.0
    for spot in spots:
        cells = np.unique((spot[:, None] + square).reshape(-1, 2), axis=0)
        z = look((cells + 0.5) * CELL)
        if not np.isfinite(z).any():
            continue
        # each cell lies under the lowest surface near it: a slit along a slope gets a sloping bottom
        far = (np.abs(cells[:, None] - cells[None]).max(axis=2) <= 2 * GROW) & np.isfinite(z)[None]
        low = np.where(far, z[None], np.inf).min(axis=1)
        low = np.where(np.isfinite(low), low, np.nanmin(z)) - SINK
        top = np.where(np.isfinite(z), z - SINK, low)
        if part is None:
            part = mesh.part(MAT)
        level = {tuple(c): v for c, v in zip(cells.tolist(), low)}
        for (x, y), v, t in zip(cells.tolist(), low, top):
            x0, x1, y0, y1 = x * CELL, (x + 1) * CELL, y * CELL, (y + 1) * CELL
            _quad(part, [(x0, y0, v), (x1, y0, v), (x1, y1, v), (x0, y1, v)], (0.0, 0.0, 1.0))
            for (dx, dy), p, q in (((1, 0), (x1, y0), (x1, y1)), ((-1, 0), (x0, y1), (x0, y0)),
                                   ((0, 1), (x1, y1), (x0, y1)), ((0, -1), (x0, y0), (x1, y0))):
                h = level.get((x + dx, y + dy))
                h = t if h is None else h          # (outside: a side up to the neighbour's surface)
                if h - v > 0.005:
                    face = [(*q, v), (*p, v), (*p, h), (*q, h)]
                    _quad(part, face, (-dx, -dy, 0.0))
                    _quad(part, face[::-1], (dx, dy, 0.0))
        done += 1
        area += len(spot) * CELL ** 2
    if done:
        log(f"Ground: {done} slits without any surface closed ({area:.1f} m²)")
    return done


def _quad(part, p, n):
    k = len(part.positions)
    a, b, c = (np.subtract(p[1], p[0]), np.subtract(p[2], p[0]), n)
    if np.cross(a, b) @ np.asarray(c, float) < 0:
        p = p[::-1]
    part.positions += [tuple(map(float, v)) for v in p]
    part.normals += [tuple(map(float, n))] * 4
    part.uvs += [((v[0] + v[1] * (n[2] == 0)) / 3.0, (v[1] if n[2] else v[2]) / 3.0) for v in p]
    part.indices += [(k, k + 1, k + 2), (k, k + 2, k + 3)]
