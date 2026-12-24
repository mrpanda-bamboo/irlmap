"""Boulders on steep ground near the route: road cuts, banks and rocky slopes get scattered rocks of
different sizes, half sunk into the ground, instead of bare stretched grass. Looks over accuracy:
there is no rock map; rocks go where the terrain is steep."""

from __future__ import annotations

import numpy as np

from ..geo import TILE
from ..mesh import Mesh
from . import trees as trees_mod

STEEP = 0.75          # tan of the slope from which rocks appear (~37 deg)
NEAR_ROUTE = 90.0     # only within this distance of the route (that is what you see while driving)
SPACING = 3.0         # candidate grid (m); density grows with the slope
ROAD_CLEAR = 1.5      # never closer than this to a carriageway edge
MAX_ROCKS = 9000

# Unit icosahedron: the base shape every rock is deformed from.
_T = (1 + 5 ** 0.5) / 2
_V = np.array([(-1, _T, 0), (1, _T, 0), (-1, -_T, 0), (1, -_T, 0), (0, -1, _T), (0, 1, _T),
               (0, -1, -_T), (0, 1, -_T), (_T, 0, -1), (_T, 0, 1), (-_T, 0, -1), (-_T, 0, 1)], float)
_V /= np.linalg.norm(_V, axis=1, keepdims=True)
_F = np.array([(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4),
               (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
               (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)])


def _subdivided():
    """Icosahedron with every face split in four (80 faces): enough to look like a rock."""
    verts = [tuple(v) for v in _V]
    index = {v: k for k, v in enumerate(verts)}
    faces = []

    def mid(a, b):
        m = (np.array(verts[a]) + np.array(verts[b])) / 2
        m = tuple(m / np.linalg.norm(m))
        if m not in index:
            index[m] = len(verts)
            verts.append(m)
        return index[m]

    for a, b, c in _F:
        ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
        faces += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
    return np.array(verts), np.array(faces)


_SV, _SF = _subdivided()


def _rock(mesh, p, z, size, rng, down):
    """One rock at (p, z): a lumpy, flattened, rotated icosphere sunk a third into the ground and
    tilted with the slope (down = unit downhill vector)."""
    v = _SV * (1 + 0.28 * (rng.random(len(_SV)) - 0.5))[:, None]     # lumps
    v = v * np.array([1.0, rng.uniform(0.6, 1.0), rng.uniform(0.45, 0.75)])   # flatter than wide
    a = rng.uniform(0, 2 * np.pi)
    rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    v = v @ rot.T
    v[:, 2] += 0.35 * (v[:, 0] * down[0] + v[:, 1] * down[1])       # lean into the slope
    v *= size
    pos = np.column_stack([p[0] + v[:, 0], p[1] + v[:, 1], z - 0.3 * size * 0.6 + v[:, 2]])
    fn = np.cross(pos[_SF[:, 1]] - pos[_SF[:, 0]], pos[_SF[:, 2]] - pos[_SF[:, 0]])
    vn = np.zeros_like(pos)
    for c in range(3):
        np.add.at(vn, _SF[:, c], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-9)
    part = mesh.part("rs_rock")
    base = len(part.positions)
    part.positions += [tuple(map(float, q)) for q in pos]
    part.normals += [tuple(map(float, q)) for q in vn]
    part.uvs += [(float(q[0] / 2.5), float((q[1] + q[2]) / 2.5)) for q in pos]
    part.indices += [tuple(int(k) + base for k in f) for f in _SF]


def build(tiles, roads, index, route, paved, log=print, seed=11) -> Mesh:
    mesh = Mesh()
    if route is None or len(route) < 2:
        return mesh
    rng = np.random.default_rng(seed)
    cand, slope, down = [], [], []
    for t in tiles:
        if t.res > 1.0:                      # coarse tiles are far from the route
            continue
        n = int(round(np.sqrt(len(t.positions))))
        z = t.positions[:, 2].reshape(n, n)
        gy, gx = np.gradient(z, t.res)
        s = np.hypot(gx, gy)
        if s.max() < STEEP:
            continue
        k = max(1, int(round(SPACING / t.res)))
        rr, cc = np.mgrid[0:n:k, 0:n:k]
        rr, cc = rr.ravel(), cc.ravel()
        ok = s[rr, cc] >= STEEP
        rr, cc = rr[ok], cc[ok]
        jitter = (rng.random((len(rr), 2)) - 0.5) * SPACING
        xy = np.column_stack([t.i * TILE + cc * t.res, t.j * TILE + rr * t.res]) + jitter
        cand.append(xy)
        slope.append(s[rr, cc])
        g = np.column_stack([-gx[rr, cc], -gy[rr, cc]])
        down.append(g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9))
    if not cand:
        log("Rocks: no steep ground near the route")
        return mesh
    xy, slope, down = np.concatenate(cand), np.concatenate(slope), np.concatenate(down)
    # near the route only
    near = np.zeros(len(xy), bool)
    cells = {}
    for k, p in enumerate(route):
        cells.setdefault((int(p[0] // NEAR_ROUTE), int(p[1] // NEAR_ROUTE)), []).append(k)
    ck = np.floor(xy / NEAR_ROUTE).astype(int)
    for k in range(len(xy)):
        ids = [i for dx in (-1, 0, 1) for dy in (-1, 0, 1) for i in cells.get((ck[k, 0] + dx, ck[k, 1] + dy), ())]
        if ids:
            near[k] = np.min(np.linalg.norm(route[ids] - xy[k], axis=1)) < NEAR_ROUTE
    keep = near & (rng.random(len(xy)) < np.clip((slope - STEEP) * 1.4 + 0.25, 0, 0.85))
    xy, slope, down = xy[keep], slope[keep], down[keep]
    edge, _, _ = trees_mod._edge_distance(xy, roads, index)
    keep = edge > ROAD_CLEAR
    if paved is not None and len(xy):
        keep &= ~paved.at(xy[:, 0], xy[:, 1])
    xy, slope, down, edge = xy[keep], slope[keep], down[keep], edge[keep]
    if len(xy) > MAX_ROCKS:
        pick = rng.choice(len(xy), MAX_ROCKS, replace=False)
        xy, slope, down, edge = xy[pick], slope[pick], down[pick], edge[pick]
    from ..scene.validate import GroundSampler   # (validate imports roads; avoid a cycle at import)
    grids = {}
    for t in tiles:
        n = int(round(np.sqrt(len(t.positions))))
        grids[(t.i, t.j)] = (t, t.positions[:, 2].reshape(n, n))
    ground = GroundSampler(grids)
    count = 0
    for p, s, d, e in zip(xy, slope, down, edge):
        z = ground(p[0], p[1])
        if z is None:
            continue
        # mostly small stones, some big boulders; small ones only close to the road
        size = float(np.clip(rng.lognormal(-0.6, 0.55), 0.15, 1.6))
        size = min(size, 0.25 + 0.35 * (e - ROAD_CLEAR))
        if size < 0.15:
            continue
        _rock(mesh, p, z, size, rng, d)
        count += 1
    log(f"Rocks: {count} on steep ground near the route")
    return mesh
