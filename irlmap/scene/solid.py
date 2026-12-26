"""Nothing is see-through. The game draws a face from its front only: a retaining wall, a house with a passage cut
through it or the edge of a square was invisible from behind or from below, one looked through the world
(user feedback, checked by tools/see_through.py).

backs(mesh)     the same faces turned round, for everything that is not there twice already (drawn only, no
                collision, no shadow)
skirts(...)     an apron under every paving edge that stands free of the ground beside it"""

from __future__ import annotations

import numpy as np

from .. import native
from ..mesh import Mesh
from . import ramps

ROADSIDE = {"irl_concrete", "rs_rail", "rs_metal", "rs_island", "rw_dark", "rw_body", "bw_wall", "bw_hedge", "irl_d_wood",
            "fs_canopy", "fs_pump", "sw_curb", "sw_walk", "rl_slope", "rl_ballast"}
DETAIL = {"irl_d_wood", "irl_d_shutter", "irl_d_stone", "irl_d_metal"}
SKIRT_MIN = 0.03        # m: a rim this far above the ground beside it gets an apron
SKIRT_MAX = 8.0         # m: the longest one (nothing below: SKIRT_VOID)
SKIRT_DECK = 1.5     # m: a deck this close under an edge carries it
SKIRT_VOID = 1.5
SKIRT_TALL = 0.75       # m: a taller one is a concrete wall


def _single(P):
    """True for triangles (n, 3, 3) that do not lie there a second time facing the other way."""
    c = np.round(P.mean(axis=1) * 50).astype(np.int64)
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    ln = np.linalg.norm(n, axis=1)
    n = n / np.maximum(ln, 1e-12)[:, None]
    key = (c[:, 0] * 73856093) ^ (c[:, 1] * 19349663) ^ (c[:, 2] * 83492791) ^ (np.round(ln * 200).astype(np.int64) * 2654435761)
    o = np.argsort(key, kind="stable")
    one = ln > 1e-9
    for k in (1, 2, 3):
        a, b = o[:-k], o[k:]
        hit = (key[a] == key[b]) & ((n[a] * n[b]).sum(axis=1) < -0.9)
        one[a[hit]] = one[b[hit]] = False
    return one


def backs(mesh: Mesh, want=None, also=()) -> Mesh:
    """also: other meshes whose faces may be the backs of this one's."""
    out = Mesh()
    full = {mat: (np.asarray(part.positions, float), np.asarray(part.indices, np.int64).reshape(-1, 3))
            for mat, part in mesh.parts.items() if len(part.indices)}
    if not full:
        return out
    # (over all materials: the timber under a roof is the back of its tiles. Turned round once more it lay in the
    # tiles' own plane, and brown boards flickered through every roof)
    alone = np.split(_single(np.concatenate([P[I] for P, I in full.values()] + [ramps.triangles(m) for m in also])),
                     np.cumsum([len(I) for _, I in full.values()]))
    for (mat, (P, I)), one in zip(full.items(), alone):
        if want is not None and mat not in want:
            continue
        part = mesh.parts[mat]
        I = I[one]
        if not len(I):
            continue
        used, sub = np.unique(I, return_inverse=True)
        q = out.part(mat)
        q.positions = [tuple(v) for v in P[used].tolist()]
        q.normals = [tuple(v) for v in (-np.asarray(part.normals, float)[used]).tolist()]
        q.uvs = [tuple(v) for v in np.asarray(part.uvs, float)[used].tolist()]
        q.indices = [tuple(t) for t in sub.reshape(-1, 3)[:, ::-1].tolist()]
    return out


def skirts(paving: Mesh, others, log=print, decks=None) -> Mesh:
    """Aprons under the free edges of the paving. others: triangle arrays of everything the edge may lie on
    (ground as drawn, road ribbons, kerbs, walls). decks: triangles of the bridge structures: an edge with one right
    under it has its own concrete face (the apron hung in the same plane down to the street below: a tall wall
    of two materials that shimmered)."""
    out = Mesh()
    T = ramps.triangles(paving)
    if native.lib is None or not len(T):
        return out
    E, o, _ = ramps.rims(T)
    A, B, n = E[:, 0], E[:, 1], o.mean(axis=1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    ln = np.hypot(*(B - A)[:, :2].T)
    base = np.r_[T.reshape(-1, 3)[:, :2].mean(axis=0), 0.0]
    bvh = native.Bvh(np.concatenate([T] + [np.asarray(o, float) for o in others if len(o)]) - base)
    drop = np.zeros((2, len(A)))
    for k, V in enumerate((A * 0.95 + B * 0.05, A * 0.05 + B * 0.95)):
        O = V + np.column_stack([n * 0.04, np.full(len(V), 0.02)]) - base
        t, i, _ = bvh.cast(O, (0, 0, -1), SKIRT_MAX)
        drop[k] = np.where(i >= 0, t - 0.02, SKIRT_VOID)
    need = drop.max(axis=0) > SKIRT_MIN
    if decks is not None and len(decks) and need.any():
        under = native.Bvh(np.asarray(decks, float) - base)
        held = np.zeros(len(A), bool)
        for f, inn in ((0.5, 0.12), (0.5, 0.4), (0.1, 0.2), (0.9, 0.2)):
            O = A * (1 - f) + B * f - np.column_stack([n * inn, np.full(len(A), -0.05)]) - base
            held |= under.cast(O, (0, 0, -1), SKIRT_DECK)[1] >= 0
        need &= ~held
    A, B, n, h0, h1 = A[need], B[need], n[need], drop[0][need] + 0.12, drop[1][need] + 0.12
    m = len(A)
    if not m:
        return out
    V = np.concatenate([A, B, B - np.column_stack([np.zeros((m, 2)), h1]), A - np.column_stack([np.zeros((m, 2)), h0])])
    N = np.tile(np.column_stack([n, np.zeros(m)]), (4, 1))
    along = np.r_[np.zeros(m), ln[need], ln[need], np.zeros(m)] / 12.0
    U = np.column_stack([along, np.r_[np.zeros(2 * m), h1, h0] / 12.0])
    r = np.arange(m)
    F = np.concatenate([np.column_stack([r, r + m, r + 2 * m]), np.column_stack([r, r + 2 * m, r + 3 * m])])
    g = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    flip = (g * N[F[:, 0]]).sum(axis=1) < 0
    F[flip] = F[flip][:, ::-1]
    tall = np.maximum(h0, h1) > SKIRT_TALL          # (asphalt standing 7 m high beside a retaining wall)
    for mat, those, size in (("pave_asphalt", ~tall, 1.0), ("pave_concrete", tall, 4.0)):
        f = F[np.tile(those, 2)]
        if not len(f):
            continue
        used, f = np.unique(f, return_inverse=True)
        f = f.reshape(-1, 3)
        q = out.part(mat)
        q.positions = [tuple(v) for v in np.concatenate([V[used], V[used]]).tolist()]
        q.normals = [tuple(v) for v in np.concatenate([N[used], -N[used]]).tolist()]
        q.uvs = [tuple(v) for v in (np.concatenate([U[used], U[used]]) * size).tolist()]
        q.indices = [tuple(t) for t in np.concatenate([f, f[:, ::-1] + len(used)]).tolist()]
    log(f"Paving: {ln[need].sum() / 1000:.1f} km of free edges closed down to the ground")
    return out
