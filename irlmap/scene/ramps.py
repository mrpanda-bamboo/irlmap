"""Asphalt wedges at the edges of the drivable surfaces.

Where a carriageway or square ends a few centimetres above the next one, or a hand-wide strip of (lower)
ground shows between the two, a wheel hits a lip. Every such edge gets a flat wedge down to (or across the
gap onto) the next drivable surface. Works on the finished triangles: whatever caused the lip."""

from __future__ import annotations

import numpy as np

from .. import native
from ..mesh import Mesh

LIP = 0.022          # m: smaller lips stay (a tyre swallows them)
DROP_MAX = 0.32      # m: higher edges are walls or terraces, not lips
GRADE = 0.13         # slope of the wedge against the road's own cross slope
REACH = np.array([0.04, 0.12, 0.22, 0.34, 0.48, 0.64, 0.82, 1.02, 1.25, 1.5])
PIECE = 0.5          # m along the edge
DRIVE, GROUND, SOLID = 1, 2, 4


SKIRTED = 9          # surface columns of a road ribbon with its two skirts (roads._ribbon)


def surface(meshes, paving=()):
    """The drivable triangles of road ribbons (without their skirts) and paving meshes."""
    out = []
    for m in meshes:
        for k, part in enumerate(m.parts.values()):
            if not len(part.indices):
                continue
            I = np.asarray(part.indices, int).reshape(-1, 3)
            if k == 0:                               # (the second part, widened strips, has none)
                c = I % SKIRTED
                I = I[~((c <= 1).all(axis=1) | (c >= SKIRTED - 2).all(axis=1))]
            out.append(np.asarray(part.positions, float)[I])
    return np.concatenate(out + [triangles(m) for m in paving] + [np.zeros((0, 3, 3))])


def triangles(mesh, want=lambda name: True):
    T = [np.asarray(p.positions, float)[np.asarray(p.indices, int).reshape(-1, 3)] for name, p in mesh.parts.items()
         if len(p.indices) and want(name)]
    return np.concatenate(T) if T else np.zeros((0, 3, 3))


def flat(T, steepest=0.45):
    """Neither upright nor degenerate."""
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    a = np.linalg.norm(n, axis=1)
    slope = np.hypot(n[:, 0], n[:, 1]) / np.maximum(np.abs(n[:, 2]), 1e-9)
    return (a > 1e-6) & (slope < steepest)


def rims(T, weld=0.02):
    """Edges only one triangle uses, or two on the same side (a ribbon folded over itself): (m, 2, 3) end points, (m, 2, 2) outward directions, (m,) outward slope."""
    q = np.round(T.reshape(-1, 3) / weld).astype(np.int64)
    _, vid = np.unique(q, axis=0, return_inverse=True)
    V = vid.reshape(-1, 3)
    E = np.concatenate([V[:, [0, 1]], V[:, [1, 2]], V[:, [2, 0]]])
    P = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    C = np.concatenate([T[:, 2], T[:, 0], T[:, 1]])
    N = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    N = np.concatenate([N, N, N])
    key = np.sort(E, axis=1)
    _, inv, cnt = np.unique(key[:, 0] * (vid.max() + 1) + key[:, 1], return_inverse=True, return_counts=True)
    d = P[:, 1, :2] - P[:, 0, :2]
    flip = np.where(E[:, 0] <= E[:, 1], 1, -1)
    c = C[:, :2] - P[:, 0, :2]
    side = np.sign(d[:, 0] * c[:, 1] - d[:, 1] * c[:, 0]) * flip       # (of the shared edge, one sense for all)
    total = np.zeros(len(cnt))
    np.add.at(total, inv, side)
    first = np.zeros(len(inv), bool)
    first[np.unique(inv, return_index=True)[1]] = True
    k = first & (np.abs(total[inv]) == cnt[inv]) & (E[:, 0] != E[:, 1])
    E, P, C, N = E[k], P[k], C[k], N[k]
    d = P[:, 1, :2] - P[:, 0, :2]
    ln = np.linalg.norm(d, axis=1)
    k = ln > 0.03
    E, P, C, N, d, ln = E[k], P[k], C[k], N[k], d[k], ln[k]
    o = np.column_stack([d[:, 1], -d[:, 0]]) / ln[:, None]
    o[((C[:, :2] - P[:, 0, :2]) * o).sum(axis=1) > 0] *= -1
    slope = -(N[:, :2] * o).sum(axis=1) / np.where(np.abs(N[:, 2]) < 1e-9, 1e-9, N[:, 2])
    # at a shared corner both edges use the mean direction: the wedges close up
    acc = np.zeros((vid.max() + 1, 2))
    np.add.at(acc, E[:, 0], o)
    np.add.at(acc, E[:, 1], o)
    m = acc[E]
    m /= np.maximum(np.linalg.norm(m, axis=2, keepdims=True), 1e-9)
    bad = (m * o[:, None]).sum(axis=2) < 0.5
    m[bad] = np.repeat(o[:, None], 2, axis=1)[bad]
    return P, m, slope


def wedges(road, others=(), walls=None, passes=2):
    """road: (n, 3, 3) drivable carriageway / paving triangles; others: ground, kerbs, footways ...;
    walls: solid triangles. Returns the wedge triangles (k, 3, 3), counter-clockwise from above."""
    none = np.zeros((0, 3, 3))
    if native.lib is None or not len(road):
        return none
    road = np.asarray(road, float)
    road = road[flat(road)]
    P, out, slope = rims(road)
    done = []
    for k in range(passes):         # (a wedge down a high lip has open sides itself: wedges for those)
        if not len(P):
            break
        T = _wedges(road, P, out, slope, others, walls)
        done.append(T)
        road = np.concatenate([road, T])
        P, out, slope = rims(T) if len(T) else (P[:0], out, slope)
    return np.concatenate(done) if done else none


def _wedges(road, P, out, slope, others, walls):
    rest = [np.asarray(o, float).reshape(-1, 3, 3) for o in others if len(o)]
    sets = [road] + rest + ([walls] if walls is not None and len(walls) else [])
    flag = np.concatenate([np.full(len(road), DRIVE)] + [np.full(len(o), GROUND) for o in rest]
                          + ([np.full(len(walls), SOLID)] if walls is not None and len(walls) else []))
    mid = P.reshape(-1, 3).mean(axis=0) * [1, 1, 0]
    bvh = native.Bvh(np.concatenate(sets) - mid, flag.astype(np.uint8))

    n = np.maximum(np.ceil(np.linalg.norm(P[:, 1, :2] - P[:, 0, :2], axis=1) / PIECE).astype(int), 1)
    e = np.repeat(np.arange(len(P)), n)
    j = np.arange(len(e)) - np.repeat(np.cumsum(n) - n, n)
    ends = []
    for u in (j / n[e], (j + 1) / n[e]):
        p = P[e, 0] + (P[e, 1] - P[e, 0]) * u[:, None]
        o = out[e, 0] + (out[e, 1] - out[e, 0]) * u[:, None]
        o /= np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-9)
        foot, ok = _foot(bvh, p - mid, o, slope[e])
        ends.append((p, o, foot, ok & ~_hidden(bvh, p - mid)))
    (pa, _, fa, oka), (pb, _, fb, okb) = ends
    fa, fb = fa + mid, fb + mid
    tris = []
    k = oka | okb         # (one end only: the wedge runs out in a point)
    fa, fb = np.where(oka[:, None], fa, pa), np.where(okb[:, None], fb, pb)
    tris.append(np.stack([pa, fa, fb], axis=1)[k])
    tris.append(np.stack([pa, fb, pb], axis=1)[k])
    T = np.concatenate(tris)
    nz = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])[:, 2]
    T = np.where((nz < 0)[:, None, None], T[:, [0, 2, 1]], T)
    return T[np.abs(nz) > 1e-4]


def _hidden(bvh, p, up=0.35):
    """Rim points under a footway or kerb: nobody drives there, a wedge would only stick out from under it."""
    t, i, _ = bvh.cast(p + [0, 0, up], (0, 0, -1), up + 0.1, want=GROUND)
    return (i >= 0) & (t < up - 0.004)


def _foot(bvh, p, o, slope):
    """Where the wedge from the rim points p in the directions o ends: (points, valid)."""
    m, K = len(p), len(REACH)
    q = (p[:, None, :2] + o[:, None] * REACH[None, :, None]).reshape(-1, 2)
    up = 0.35
    org = np.column_stack([q, np.repeat(p[:, 2] + up, K)])
    t, i, _ = bvh.cast(org, (0, 0, -1), up + 1.0, want=DRIVE | GROUND)
    td, id_, _ = bvh.cast(org, (0, 0, -1), up + 1.0, want=DRIVE)
    z = np.where(i >= 0, p[:, 2].repeat(K) + up - t, np.nan).reshape(m, K)
    # a drivable surface, open from above (not one under the ground or a kerb)
    dr = ((id_ >= 0) & (np.abs(td - t) < 0.004)).reshape(m, K)
    s0 = np.clip(slope, -0.15, 0.15)[:, None]
    d = REACH[None]
    rel = (z - p[:, 2:3] - s0 * d)                       # against the road carried on straight
    fits = dr & (np.abs(rel) <= GRADE * d)
    first = np.where(fits.any(axis=1), fits.argmax(axis=1), -1)
    far = dr[:, -1] & (rel[:, -1] < 0) & (rel[:, -1] > -DROP_MAX) & (first < 0)      # deeper: as long as it gets
    first = np.where(far, K - 1, first)
    r = np.arange(m)
    k = np.maximum(first, 0)
    ze = z[r, k]
    line = p[:, 2:3] + (ze - p[:, 2])[:, None] * d / REACH[k][:, None]
    inner = np.arange(K)[None] < k[:, None]
    lip = np.where(inner, line - np.nan_to_num(z, nan=-1e3), -np.inf).max(axis=1)
    over = np.where(inner, np.nan_to_num(z, nan=-1e3) - line, -np.inf).max(axis=1)
    near = z[:, 0] - p[:, 2]
    ok = (first > 0) & (lip > LIP) & (over < 0.05) & ~(near > 0.01)      # (covered rims: nothing to do)
    # never through a wall or parapet (from a step behind the rim: a level wall stands on the very line)
    _, w, _ = bvh.cast(np.column_stack([p[:, :2] - o * 0.3, p[:, 2] + 0.12]), np.column_stack([o, np.zeros(m)]),
                       REACH[k] + 0.35, want=SOLID, any_hit=True)
    ok &= w < 0
    foot = np.column_stack([p[:, :2] + o * REACH[k][:, None], np.where(ok, ze, p[:, 2]) - 0.004])
    return foot, ok


def add(mesh: Mesh, T, mat="pave_asphalt"):
    """Appends wedge triangles to a paving mesh (world texture coordinates as the paving)."""
    if not len(T):
        return
    part = mesh.part(mat)
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    base = len(part.positions)
    V = T.reshape(-1, 3)
    part.positions = list(part.positions) + [tuple(v) for v in V.tolist()]
    part.normals = list(part.normals) + [tuple(v) for v in np.repeat(n, 3, axis=0).tolist()]
    part.uvs = list(part.uvs) + [(x / 12.0, y / 12.0) for x, y, _ in V.tolist()]
    part.indices = [tuple(t) for t in np.asarray(part.indices, int).reshape(-1, 3).tolist()] \
        + [(base + 3 * i, base + 3 * i + 1, base + 3 * i + 2) for i in range(len(T))]
