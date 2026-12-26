"""The foot of retaining and drop walls: level paving in front of them and no terrain sticking through.

The terrain is a 1 m grid: between a vertex on the bank behind a wall and one in front of it runs a slanted
triangle that came out of the wall's face as a row of grey cones, and the paving, laid on the averaged ground,
climbed a little up every wall (user feedback: spikes at the foot of the walls)."""
from __future__ import annotations

import numpy as np

FLAT = 3.0          # m before a retaining wall in which the paving is levelled to what lies further out
SLOPE = 0.05        # ... but for this cross slope
PAST = 3.0          # m beyond a wall's end over which the paving comes back up
FRONT = 1.3         # m before a wall in which the ground stays under the wall's foot
INSIDE = 0.05       # m behind the face: where the ground is cut
TILE = 128


class Paving:
    """All paving of a mesh as arrays with a coarse grid over its points; write() puts the heights back."""

    def __init__(self, mesh):
        self.parts = [p for mat, p in mesh.parts.items() if mat.startswith("pave_") and p.positions]
        n = np.cumsum([0] + [len(p.positions) for p in self.parts])
        self.P = np.concatenate([np.asarray(p.positions, float).reshape(-1, 3) for p in self.parts]) if self.parts else np.zeros((0, 3))
        self.old = self.P[:, 2].copy()
        self.I = np.concatenate([np.asarray(p.indices, int).reshape(-1, 3) + a for p, a in zip(self.parts, n)]) if self.parts \
            else np.zeros((0, 3), int)
        self.n = n
        self.by, self.tri = self._cells(self.P[:, :2]), self._cells(self.P[self.I[:, 0], :2])
        _, self.weld = np.unique(np.round(self.P * 50).astype(np.int64), axis=0, return_inverse=True)
        self.weld = self.weld.ravel()

    @staticmethod
    def _cells(p):
        c = np.floor(p / 16.0).astype(np.int64)
        key = c[:, 0] * 1_000_003 + c[:, 1]
        o = np.argsort(key, kind="stable")
        k, a = np.unique(key[o], return_index=True)
        return dict(zip(k.tolist(), np.split(o, a[1:]))) if len(p) else {}

    def near(self, cells, lo, hi):
        i0, i1 = np.floor(lo / 16.0).astype(int), np.floor(hi / 16.0).astype(int)
        out = [cells[k] for i in range(i0[0], i1[0] + 1) for j in range(i0[1], i1[1] + 1) if (k := i * 1_000_003 + j) in cells]
        return np.concatenate(out) if out else np.zeros(0, int)

    def joined(self, idx, seeds, lo, hi):
        """Mask over the points idx: joined with one of the seeds (mask) by triangles that lie wholly in idx."""
        t = self.I[self.near(self.tri, lo - 8, hi + 8)]
        w, local = np.unique(self.weld[idx], return_inverse=True)
        local = local.ravel()
        q = self.weld[t]
        t = np.searchsorted(w, q)
        t = t[(w[np.minimum(t, len(w) - 1)] == q).all(axis=1)] if len(w) else t[:0]
        if not len(t):
            return np.ones(len(idx), bool)
        on = np.zeros(len(w), bool)
        on[local[seeds]] = True
        while True:
            new = t[on[t].any(axis=1)].ravel()
            if on[new].all():
                return on[local]
            on[new] = True

    def ease(self, cw=None, steep=0.8, rise=0.9, rounds=6):
        """Where a levelled strip ends the paving is no steeper than `steep`: upright scraps between the strip and the
        points beside it come down (never a point on a carriageway)."""
        e = np.concatenate([self.I[:, [0, 1]], self.I[:, [1, 2]], self.I[:, [2, 0]]])
        e = np.concatenate([e, e[:, ::-1]])
        d = np.hypot(*(self.P[e[:, 0], :2] - self.P[e[:, 1], :2]).T)
        z = self.P[:, 2].copy()
        low = np.zeros(int(self.weld.max()) + 1) if len(self.weld) else np.zeros(0)
        for _ in range(rounds):
            up = z[e[:, 0]] - z[e[:, 1]]
            k = np.flatnonzero((up > rise) & (up > steep * d))
            if not len(k):
                break
            want = np.full(len(low), np.inf)
            np.minimum.at(want, self.weld[e[k, 0]], z[e[k, 1]] + np.maximum(steep * d[k], rise * 0.8))
            z = np.minimum(z, want[self.weld])
        m = np.flatnonzero(z < self.P[:, 2] - 1e-6)
        if len(m) and cw is not None and cw:
            m = m[~cw.hits(self.P[m, :2], self.P[m, 2] - 0.4, self.P[m, 2] + 0.4)]
        self.P[m, 2] = z[m]
        return len(m)

    def write(self):
        for p, a, b in zip(self.parts, self.n, self.n[1:]):
            for i in (np.flatnonzero(self.P[a:b, 2] < self.old[a:b] - 1e-4)).tolist():
                x = p.positions[i]
                p.positions[i] = (x[0], x[1], float(self.P[a + i, 2]))
        self.old = self.P[:, 2].copy()


def level(mesh, seg, cw=None, edge=()) -> np.ndarray:
    """Paving (pave_*) beside the wall line seg ((n, 3), paving on its left) no longer climbs towards it.
    mesh: a Mesh, or a Paving for many walls in a row. cw: Carriageways, kept as they are. edge: keys (5 cm) of the
    edge points of THIS wall. Only paving joined with that edge is touched: with two walls close behind each other
    the yard above was pulled down with the street below. Returns seg with the new height of the paving's edge."""
    pav = mesh if isinstance(mesh, Paving) else Paving(mesh)
    seg = np.asarray(seg, float).copy()
    lo, hi = seg[:, :2].min(axis=0) - 5, seg[:, :2].max(axis=0) + 5
    idx = pav.near(pav.by, lo, hi)
    idx = idx[((pav.P[idx, :2] >= lo) & (pav.P[idx, :2] <= hi)).all(axis=1)]
    if not len(idx):
        return seg
    Q = pav.P[idx]
    d = np.diff(seg[:, :2], axis=0)
    ln = np.maximum(np.hypot(*d.T), 1e-9)
    at0 = np.r_[0.0, np.cumsum(ln)]

    nrm = np.column_stack([-d[:, 1], d[:, 0]]) / ln[:, None]          # towards the paving
    node = np.vstack([nrm[:1], nrm[:-1] + nrm[1:], nrm[-1:]])         # ... at the points of the line

    def place(p):
        """(distance to the line, place along it, on the paving's side?, m beyond the line's ends) of points p.
        Beside a bend the nearest place is the bend itself (points there were left out: single spikes of asphalt)."""
        best, s, side, past = np.full(len(p), np.inf), np.zeros(len(p)), np.zeros(len(p), bool), np.zeros(len(p))
        for k in range(len(ln)):
            r = p - seg[k, :2]
            f = r @ d[k] / ln[k] ** 2
            u = np.clip(f, 0, 1)
            q = r - u[:, None] * d[k]
            e = np.hypot(*q.T)
            m = e < best - 1e-9
            to = np.where((f < 0)[:, None], node[k], np.where((f > 1)[:, None], node[k + 1], nrm[k]))
            best[m], s[m] = e[m], at0[k] + u[m] * ln[k]
            side[m] = ((q * to).sum(axis=1) > -0.05)[m]
            out = np.zeros(len(p))
            if k == 0:
                out = np.maximum(out, -f * ln[k])
            if k == len(ln) - 1:
                out = np.maximum(out, (f - 1) * ln[k])
            past[m] = out[m]
        return best, s, side, past
    e, s, side, past = place(Q[:, :2])
    if len(edge):
        on = np.array([(x, y) in edge for x, y in np.round(Q[:, :2] * 20).astype(np.int64).tolist()], bool) & (e < 1.35)
        side, e = side | on, np.where(on, 0.0, e)
    else:
        on = side & (e < 1.0)
    front = side & (e < FLAT + 1.3)
    if on.any():
        front |= e < 1.35         # (points of the same paving just behind the straightened line go down with it)
        f = np.flatnonzero(front)
        front[f] = pav.joined(idx[f], on[f], lo, hi)
        e = np.where(front & ~side, 0.0, e)
        side = front
    far = side & (past < 0.05) & (e > FLAT - 0.3) & (e < FLAT + 1.3)
    if far.sum() < 2:
        return seg
    grid = np.arange(0.0, at0[-1] + 1.0, 1.0)
    ref = np.array([np.median(Q[far, 2][m]) if (m := np.abs(s[far] - g) < 1.6).any() else np.nan for g in grid])
    ok = np.isfinite(ref)
    near = np.abs(grid[:, None] - grid[ok][None, :]).min(axis=1) < 3.0

    def lowered(z, e_, s_, past_=0.0):
        want = np.interp(s_, grid[ok], ref[ok]) + SLOPE * np.maximum(FLAT - e_, 0.0)
        w = np.clip((FLAT + 1.0 - e_) / 1.5, 0.0, 1.0)
        w = np.where(np.interp(s_, grid, near.astype(float)) > 0.99, w * w * (3 - 2 * w), 0.0)
        w = w * np.clip(1.0 - past_ / PAST, 0.0, 1.0)
        return np.where(want < z, z + w * (want - z), z)
    z = np.where(side, lowered(Q[:, 2], e, s, past), Q[:, 2])
    if cw is not None and cw:
        z = np.where(cw.hits(Q[:, :2], Q[:, 2] - 0.4, Q[:, 2] + 0.4), Q[:, 2], z)
    pav.P[idx, 2] = np.minimum(pav.P[idx, 2], z)
    if pav is not mesh:
        pav.write()
    seg[:, 2] = np.minimum(seg[:, 2], lowered(seg[:, 2], np.zeros(len(seg)), at0))
    return seg


def cut(tiles, feet, log=print, held=None) -> int:
    """Cut the ground at walls. feet: [(a, b, n, za, zb[, ta, tb])]: the wall's face from a to b (2D), n towards its
    low side, za / zb the height the ground must stay under there, ta / tb the top of the wall: a bank that goes on
    rising behind it starts at the top (between the two one looked into the hill through a row of slits). Triangles through the wall end in it on both
    sides: behind at their height, in front at the foot. held(xy) -> mask: ground that stays as it is, the hill closed
    over a tunnel mouth (a wall down at the street pulled spikes out of it). Returns the triangles cut."""
    by = {}
    for f in feet:
        a, b = np.asarray(f[0], float), np.asarray(f[1], float)
        lo, hi = np.floor((np.minimum(a, b) - 2) / TILE).astype(int), np.floor((np.maximum(a, b) + 2) / TILE).astype(int)
        for i in range(lo[0], hi[0] + 1):
            for j in range(lo[1], hi[1] + 1):
                by.setdefault((i, j), []).append((a, b, np.asarray(f[2], float), float(f[3]), float(f[4]), *(f[5:7] if len(f) > 6 else (np.inf, np.inf))))
    total = 0
    for tl in tiles:
        mine = by.get((tl.i, tl.j))
        if mine and len(tl.indices):
            total += _cut_tile(tl, mine, held)
    if total:
        log(f"Terrain: {total} triangles cut at the foot of walls")
    return total


def _cut_tile(tl, feet, held=None) -> int:
    P = np.asarray(tl.positions, float).copy()
    N, U = np.asarray(tl.normals, float), np.asarray(tl.uvs, float)
    I = np.asarray(tl.indices).reshape(-1, 3)
    V = np.column_stack([P, N, U])
    n0 = len(V)
    done = 0
    for a, b, n, za, zb, ta, tb in feet:
        d = b - a
        L = float(np.hypot(*d))
        if L < 0.05:
            continue
        t = d / L
        a = a - n * INSIDE
        lo, hi = np.minimum(a, b) - 2.0, np.maximum(a, b) + 2.0
        near = np.flatnonzero((V[:, :2] >= lo).all(axis=1) & (V[:, :2] <= hi).all(axis=1))
        if not len(near):
            continue
        flag = np.zeros(len(V), bool)
        flag[near] = True
        stay = np.zeros(len(V), bool)
        if held is not None:
            stay[near] = held(V[near, :2]) & (V[near, 2] > max(za, zb) + 2.0)
        cand = np.flatnonzero(flag[I].any(axis=1) & ~stay[I].any(axis=1))
        T = I[cand]
        sd = (V[T][:, :, :2] - a) @ n
        cross = (sd > 1e-3).any(axis=1) & (sd < -1e-3).any(axis=1)
        gone, new_v, new_i = [], [], []
        for c, tri, q in zip(cand[cross], T[cross], sd[cross]):
            polys = {1.0: [], -1.0: []}
            hit = False
            for k in range(3):
                i0, i1, s0, s1 = tri[k], tri[(k + 1) % 3], q[k], q[(k + 1) % 3]
                for sg in (1.0, -1.0):
                    if s0 * sg >= -1e-3:
                        polys[sg].append(V[i0])
                if (s0 > 1e-3 and s1 < -1e-3) or (s0 < -1e-3 and s1 > 1e-3):
                    v = V[i0] + (V[i1] - V[i0]) * (s0 / (s0 - s1))
                    s = float((v[:2] - a) @ t)
                    low = v.copy()
                    if -0.02 <= s <= L + 0.02:
                        foot = za + (zb - za) * np.clip(s / L, 0, 1)
                        if v[2] > foot:
                            low[2], hit = foot, True
                            v[2] = min(v[2], ta + (tb - ta) * np.clip(s / L, 0, 1) if np.isfinite(ta + tb) else np.inf)
                    polys[1.0].append(low)
                    polys[-1.0].append(v)
            if not hit:
                continue
            gone.append(c)
            for poly in polys.values():
                if len(poly) >= 3:
                    base = len(V) + len(new_v)
                    new_v += poly
                    new_i += [(base, base + k, base + k + 1) for k in range(1, len(poly) - 1)]
        if gone:
            keep = np.ones(len(I), bool)
            keep[gone] = False
            V = np.concatenate([V, np.asarray(new_v)])
            stay = np.r_[stay, np.zeros(len(new_v), bool)]
            I = np.concatenate([I[keep], np.asarray(new_i, I.dtype)])
            done += len(gone)
        # the ground right before the wall
        r = V[:, :2] - a
        s, e = r @ t, r @ n
        m = np.flatnonzero((s >= -0.02) & (s <= L + 0.02) & (e > 0.02) & (e < FRONT) & ~stay)
        if len(m):
            foot = za + (zb - za) * np.clip(s[m] / L, 0, 1) + 0.25 * e[m]
            V[m, 2] = np.minimum(V[m, 2], foot)
    dt = tl.positions.dtype
    tl.positions = V[:, :3].astype(dt)
    if len(V) > n0:
        tl.normals = V[:, 3:6].astype(tl.normals.dtype)
        tl.uvs = V[:, 6:8].astype(tl.uvs.dtype)
        tl.indices = I
    return done
