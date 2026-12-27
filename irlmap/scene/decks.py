"""One bridge = one body.

Every carriageway, tram track and footway of a bridge used to build its own slab, underside and parapets. Where they
met, that left stubs of parapet in the lanes, open ends, steps and slivers. Here all strips that lie side by
side at one level are one platform: `Field` holds the signed distance to its edge (+ inside) on a lattice, `fill` closes the
strips between them with asphalt, `edge` is its outline, and `shell` builds from that one line the parapet, the
face down to the underside and the underside itself. Decks above each other stay apart (a lattice point has one
entry per level)."""

from __future__ import annotations

import numpy as np

from ..mesh import Mesh
from . import roads as R

CELL = 1.0             # m lattice
REACH = 4.0            # m beyond an edge the distance is known
LEVEL = 0.9            # m: strips closer in height than this are one platform
GAP = {("road", "road"): 1.8, ("road", "tram"): 5.0, ("tram", "tram"): 5.5, ("rail", "rail"): 3.5}
LAP = 0.5              # m a strip runs on into what follows it
SINK = 0.02            # m the filling lies under a carriageway it touches
COVER = 0.45           # m inside a carriageway: nothing to fill
SOLID = {"road": 1.3, "tram": 3.4, "rail": 3.4}   # m over the ground up to which a deck is solid down to it
MIN_WALL = 3.0         # m: shorter pieces of parapet are left out, shorter openings in it closed
HOLE = 90.0            # m2: a smaller opening between the lanes of one bridge is closed
LOW_DROP = 0.45        # m of drop beside a tram / rail deck from which it has a parapet
WIDTH = {"road": R.PARAPET[0], "tram": 0.3, "rail": 0.25}
HEIGHT = {"road": R.PARAPET[1], "tram": 0.9, "rail": 1.0}


class Strip:
    """A strip of deck: axis points P (n, 2), axis height z, half widths and edge heights left / right, underside."""

    def __init__(self, P, z, hl, hr, zl=None, zr=None, bot=None, kind="road", rank=0.0, road=-1, style=(None, None),
                 no_wall=None, seg=None):
        self.P, self.z = np.asarray(P, float), np.asarray(z, float)
        n = len(self.P)
        full = lambda v: np.broadcast_to(np.asarray(v, float), (n,)).copy()
        self.hl, self.hr = full(hl), full(hr)
        self.zl, self.zr = full(self.z if zl is None else zl), full(self.z if zr is None else zr)
        self.bot = full(self.z - R.DECK if bot is None else bot)
        self.kind, self.rank, self.road, self.style = kind, rank, road, style
        self.no = np.zeros((n, 2), bool) if no_wall is None else np.asarray(no_wall, bool)
        self.seg = np.ones(max(n - 1, 0), bool) if seg is None else np.asarray(seg, bool)

    def tangent(self, k):
        d = self.P[min(k + 1, len(self.P) - 1)] - self.P[max(k - 1, 0)]
        return d / max(float(np.linalg.norm(d)), 1e-9)


def road_strips(roads, bottom=None, stone=(), steel=lambda r, side, st: False):
    """The strips of all road bridges (with footways and the edge the parapet stands on)."""
    out = []
    for ri, r in enumerate(roads):
        if not r.bridge or r.tunnel or r.z is None or len(r.pts) < 2:
            continue
        shown = R.drawn(r)
        if not shown.any():
            continue
        n = len(r.pts)
        fl = r.flare if r.flare is not None and len(r.flare) == n else np.zeros(n)
        walks = getattr(r, "walks", None) or {}
        e = r.cross_z(np.arange(n), np.column_stack([np.full(n, r.hw), np.full(n, -r.hw)]))
        half, ze = [], []
        for c, side in enumerate((1.0, -1.0)):
            w = walks.get(side, 0.0)
            half.append(r.hw + fl + R.SKIRT + w)
            ze.append(e[:, c] + (0.12 + 0.02 * w if w else 0.0))
        no = np.zeros((n, 2), bool)
        if r.cut is not None and len(r.cut) == n:       # (a level wall stands there)
            no[:, 0], no[:, 1] = np.isfinite(r.cut[:, 1]), np.isfinite(r.cut[:, 0])
            half[0], half[1] = np.minimum(half[0], r.cut[:, 1]), np.minimum(half[1], -r.cut[:, 0])
        st = ri in stone
        style = tuple("stone" if st else "steel" if steel(r, side, st) else "concrete" for side in (1.0, -1.0))
        out.append(Strip(r.pts, r.z, *half, *ze, None if bottom is None else bottom.get(ri), "road", R._key(roads, ri), ri,
                         style, no, shown[:-1] | shown[1:]))
    return out


class Field:
    """layers: one row per lattice point and level: node (ix, iy), f (signed distance, + inside), z, bot, owner strip."""

    def __init__(self, strips, cell=CELL):
        self.strips, self.cell = strips, cell
        N, F, Z, B, S, U, K = [], [], [], [], [], [], []
        for si, s in enumerate(strips):
            rows = self._rows(si, s)
            if rows is None:
                continue
            for a, v in zip((N, F, Z, B, S, U, K), rows):
                a.append(v)
        self.n = 0
        if not N:
            return
        N, F, Z, B, S, U, K = (np.concatenate(v) for v in (N, F, Z, B, S, U, K))
        o = np.lexsort((Z, N[:, 1], N[:, 0]))
        N, F, Z, B, S, U, K = N[o], F[o], Z[o], B[o], S[o], U[o], K[o]
        new = np.r_[True, (np.diff(N, axis=0) != 0).any(axis=1) | (np.diff(Z) > LEVEL)]
        g = np.cumsum(new) - 1
        self._reduce(g, N, F, Z, B, S, U, K)

    def _rows(self, si, s):
        """Lattice points near strip s: (node, distance, height, underside, strip, outward direction, point)."""
        P, c = s.P, self.cell
        d = np.diff(P, axis=0)
        L = np.linalg.norm(d, axis=1)
        out = []
        for i in np.flatnonzero(s.seg & (L > 1e-6)):
            j = i + 1
            first, last = i == 0 or not s.seg[i - 1], j == len(P) - 1 or not s.seg[j]
            r = max(s.hl[i], s.hl[j], s.hr[i], s.hr[j]) + REACH
            lo = np.ceil((np.minimum(P[i], P[j]) - r) / c).astype(int)
            hi = np.floor((np.maximum(P[i], P[j]) + r) / c).astype(int)
            gx, gy = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), indexing="ij")
            node = np.column_stack([gx.ravel(), gy.ravel()])
            q = node * c - P[i]
            e = d[i] / L[i]
            along, off = q @ e, q[:, 1] * e[0] - q[:, 0] * e[1]
            keep = (along > (-REACH if first else -r)) & (along < L[i] + (REACH if last else r))
            node, along, off = node[keep], along[keep], off[keep]
            t = np.clip(along / L[i], 0, 1)
            over = np.where(along < 0, -along, np.maximum(along - L[i], 0.0))
            mix = lambda v: v[i] * (1 - t) + v[j] * t
            left = off >= 0
            hw = np.where(left, mix(s.hl), mix(s.hr))
            lat = hw - np.abs(off)
            at_end = ((along < 0) & first) | ((along > L[i]) & last)
            bend = (over > 0) & ~at_end                    # the wedge of a bend: round the joint
            lat = np.where(bend, hw - np.hypot(off, over), lat)
            # (a point beside the segment before or after belongs to that one: no round cap over its end)
            if not first:
                e0 = d[i - 1] / max(L[i - 1], 1e-9)
                lat = np.where((along < 0) & (q[keep] @ e0 < 0), -REACH, lat)
            if not last:
                e1 = d[j] / max(L[j], 1e-9) if j < len(L) else e
                lat = np.where((along > L[i]) & ((q[keep] - d[i]) @ e1 > 0), -REACH, lat)
            end = np.full(len(t), np.inf)
            if first:
                end = np.minimum(end, along + LAP)
            if last:
                end = np.minimum(end, L[i] - along + LAP)
            f = np.where((end < 0) & (lat < 0), -np.hypot(np.minimum(end, 0), np.minimum(lat, 0)), np.minimum(lat, end))
            ok = f > -REACH
            if not ok.any():
                continue
            node, f, t, off, left, lat, end = node[ok], f[ok], t[ok], off[ok], left[ok], lat[ok], end[ok]
            ze = np.where(left, s.zl[i] * (1 - t) + s.zl[j] * t, s.zr[i] * (1 - t) + s.zr[j] * t)
            za = s.z[i] * (1 - t) + s.z[j] * t
            hw = np.where(left, s.hl[i] * (1 - t) + s.hl[j] * t, s.hr[i] * (1 - t) + s.hr[j] * t)
            z = za + (ze - za) * np.clip(np.abs(off) / np.maximum(hw, 1e-6), 0, 1)
            nrm = np.array([-e[1], e[0]])
            u = np.where(left[:, None], nrm, -nrm)
            u = np.where((end < lat)[:, None], np.where((along[ok] < L[i] / 2)[:, None], -e, e), u)
            out.append((node, f, z, s.bot[i] * (1 - t) + s.bot[j] * t, u, np.where(t < 0.5, i, j), ~left + 2 * (end < lat)))
        if not out:
            return None
        node, f, z, bot, u, k, left = (np.concatenate(v) for v in zip(*out))
        o = np.lexsort((-f, node[:, 1], node[:, 0]))
        node, f, z, bot, u, k, left = node[o], f[o], z[o], bot[o], u[o], k[o], left[o]
        # (a strip may pass over itself: one entry per level)
        first = np.r_[True, (np.diff(node, axis=0) != 0).any(axis=1)]
        g = np.cumsum(first) - 1
        zf = z[np.flatnonzero(first)][g]
        two = np.abs(z - zf) > 3.0
        if two.any():
            m = np.flatnonzero(two)
            m = m[np.r_[True, (np.diff(node[m], axis=0) != 0).any(axis=1)]]
            first[m] = True
        node, f, z, bot, u, k, left = node[first], f[first], z[first], bot[first], u[first], k[first], left[first]
        return node, f, z, bot, np.full(len(f), si), u, k * 4 + left

    def _reduce(self, g, N, F, Z, B, S, U, K):
        """All strips of one level at a point -> one row."""
        n = int(g[-1]) + 1
        # (roads before tracks; of two roads the one that owns their junction)
        rank = np.zeros(len(self.strips), int)
        order = sorted(range(len(rank)), key=lambda k: (self.strips[k].kind == "road", self.strips[k].rank))
        rank[order] = np.arange(len(rank))
        kind = np.array([s.kind for s in self.strips])
        self.n = n
        start = np.flatnonzero(np.r_[True, np.diff(g) > 0])
        self.node = N[start]
        f = np.maximum.reduceat(F, start)
        # who gives the height: the most important strip that covers the point, else the near ones by distance
        inside = F > 0
        o = np.lexsort((np.where(inside, rank[S], F - 1e6), inside, g))
        top = o[np.r_[start[1:], len(o)] - 1]
        w = np.where(inside, 0.0, 1.0 / (np.abs(F) + 0.05) ** 2)
        blend = np.add.reduceat(w * Z, start) / np.maximum(np.add.reduceat(w, start), 1e-12)
        blb = np.add.reduceat(w * B, start) / np.maximum(np.add.reduceat(w, start), 1e-12)
        cov = inside[top]
        z, bot = np.where(cov, Z[top], blend), np.where(cov, B[top], blb)
        near = np.lexsort((F, g))[np.r_[start[1:], len(F)] - 1]       # nearest edge: style, kind
        # a gap between two strips that face each other is part of the platform
        size = np.diff(np.r_[start, len(F)])
        for a in np.flatnonzero((size > 1) & (f <= 0.6)):
            r = np.arange(start[a], start[a] + size[a])
            if len(r) > 6:
                r = r[np.argsort(-F[r])[:6]]
            for x in range(len(r)):
                for y in range(x + 1, len(r)):
                    p, q = r[x], r[y]
                    if F[p] > 0.6 or F[q] > 0.6 or U[p] @ U[q] > -0.3:
                        continue
                    G = GAP.get((kind[S[p]], kind[S[q]])) or GAP.get((kind[S[q]], kind[S[p]])) or 1.5
                    gap = -(F[p] + F[q])
                    if gap < G:
                        f[a] = max(f[a], min((G - gap) / 2, 1.0))
        self.f, self.z, self.bot, self.of, self.at = f, z, bot, S[near], K[near]
        road = np.where(kind[S] == "road", F, -REACH)
        self.froad = np.maximum.reduceat(road, start)
        self.cells = self._cells()

    def _cells(self):
        """Lattice squares with something of the platform: (m, 4) rows of the corners (ccw), -1 = far outside."""
        look = {}
        for k, (x, y) in enumerate(self.node.tolist()):
            look.setdefault((x, y), []).append(k)
        z, seen = self.z, set()
        for k in np.flatnonzero(self.f > 0).tolist():
            x, y = self.node[k]
            for ox in (0, -1):
                for oy in (0, -1):
                    c = []
                    for dx, dy in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        if (ox + dx, oy + dy) == (0, 0):
                            c.append(k)
                            continue
                        best, bd = -1, LEVEL
                        for m in look.get((x + ox + dx, y + oy + dy), ()):
                            if abs(z[m] - z[k]) < bd:
                                best, bd = m, abs(z[m] - z[k])
                        c.append(best)
                    seen.add((int(x + ox), int(y + oy), *c))
        # (a corner missing from one view of a square but known in another: keep the fuller one)
        best = {}
        for t in seen:
            for m in t[2:]:
                if m >= 0 and self.f[m] > 0:
                    key = (t[0], t[1], m)
                    if key not in best or sum(v >= 0 for v in t[2:]) > sum(v >= 0 for v in best[key][2:]):
                        best[key] = t
        out, used = [], set()
        for t in sorted(set(best.values()), key=lambda t: -sum(v >= 0 for v in t[2:])):
            mine = {(t[0], t[1], m) for m in t[2:] if m >= 0 and self.f[m] > 0}
            if mine & used:
                continue
            used |= mine
            out.append(t)
        self.xy0 = np.array([t[:2] for t in out], int).reshape(-1, 2)
        return np.array([t[2:] for t in out], int).reshape(-1, 4)

    def polygons(self):
        """Per square the part inside: lists of (key, xy, z, bot, froad) corners, and the outline pieces
        (key a, key b) with the platform on their left. Keys: a row number, or ('e', row, row / square corner)."""
        off = np.array([(0, 0), (1, 0), (1, 1), (0, 1)])
        polys, edges, vert = [], [], {}
        for (x, y), c in zip(self.xy0.tolist(), self.cells.tolist()):
            f = [self.f[k] if k >= 0 else -REACH for k in c]
            zc = [self.z[k] for k in c if k >= 0]
            z0, b0 = float(np.mean(zc)), float(np.mean([self.bot[k] for k in c if k >= 0]))
            P = [((x + off[i][0]) * self.cell, (y + off[i][1]) * self.cell) for i in range(4)]
            V = [(P[i], self.z[k] if k >= 0 else z0, self.bot[k] if k >= 0 else b0, self.froad[k] if k >= 0 else -REACH)
                 for i, k in enumerate(c)]
            poly, cross = [], []
            for i in range(4):
                j = (i + 1) % 4
                if f[i] > 0:
                    vert[c[i]] = V[i]
                    poly.append(c[i])
                if (f[i] > 0) != (f[j] > 0):
                    t = f[i] / (f[i] - f[j])
                    a, b = (c[i], c[j]) if f[i] > 0 else (c[j], c[i])
                    far = (x + off[j if f[i] > 0 else i][0], y + off[j if f[i] > 0 else i][1])
                    key = ("e", a, far)
                    if key not in vert:
                        p = tuple(V[i][0][m] * (1 - t) + V[j][0][m] * t for m in (0, 1))
                        vert[key] = (p, V[i][1] * (1 - t) + V[j][1] * t, V[i][2] * (1 - t) + V[j][2] * t,
                                     V[i][3] * (1 - t) + V[j][3] * t)
                    poly.append(key)
                    cross.append((key, f[i] > 0))
            if len(poly) < 3:
                continue
            polys.append(poly)
            # inside -> outside at `out`, back in at the next one: the outline runs out -> in
            for m, (key, leaves) in enumerate(cross):
                if leaves:
                    edges.append((key, cross[(m + 1) % len(cross)][0]))
        self.vert = vert
        return polys, edges

    def outline(self):
        """Chains of keys along the edge of the platforms (platform on the left); closed ones repeat their first.
        Small openings are closed first: rings of parapet stood round them in the middle of the bridge."""
        out = self._trace()
        for _ in range(2):
            if not self._close(out):
                break
            self.cells = self._cells()
            out = self._trace()
        self._even(out)
        return out

    def _close(self, chains):
        """Lattice points inside small openings become part of the platform -> how many."""
        c, add, m = self.cell, [], 0
        look = {}
        for k, (x, y) in enumerate(self.node.tolist()):
            look.setdefault((x, y), []).append(k)
        for ch in chains:
            if ch[0] != ch[-1]:
                continue
            P = np.array([self.vert[k][0] for k in ch])
            A = 0.5 * float(np.sum(P[:-1, 0] * P[1:, 1] - P[1:, 0] * P[:-1, 1]))
            if not -HOLE < A < 0:                     # (platform on the left: an opening runs clockwise)
                continue
            zc = np.array([self.vert[k][1] for k in ch])
            lo, hi = np.ceil(P.min(axis=0) / c).astype(int), np.floor(P.max(axis=0) / c).astype(int)
            gx, gy = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), indexing="ij")
            q = np.column_stack([gx.ravel(), gy.ravel()])
            q = q[_inside(q * c, P[:-1])]
            for x, y in q.tolist():
                d = np.hypot(P[:, 0] - x * c, P[:, 1] - y * c)
                w = 1 / (d + 0.2) ** 2
                z = float(w @ zc / w.sum())
                near = [k for k in look.get((x, y), ()) if abs(self.z[k] - z) < 2 * LEVEL]
                key = ch[int(d.argmin())]
                e = key[1] if isinstance(key, tuple) else key
                if near:
                    k = min(near, key=lambda k: abs(self.z[k] - z))
                    if self.f[k] <= 0.5:
                        self.f[k], self.z[k] = 0.5, z
                        m += 1
                else:
                    add.append((x, y, z, self.bot[e] + z - self.z[e], self.of[e], self.at[e]))
        if add:
            a = np.array(add, float)
            self.node = np.vstack([self.node, a[:, :2].astype(self.node.dtype)])
            for name, v in (("f", np.full(len(a), 0.5)), ("z", a[:, 2]), ("bot", a[:, 3]), ("of", a[:, 4]), ("at", a[:, 5]),
                            ("froad", np.full(len(a), -REACH))):
                old = getattr(self, name)
                setattr(self, name, np.r_[old, v.astype(old.dtype)])
            self.n = len(self.node)
        return m + len(add)

    def _even(self, chains):
        """The outline follows a lattice: its little steps are evened out (no carriageway loses more than a hand)."""
        for ch in chains:
            closed = ch[0] == ch[-1]
            k = ch[:-1] if closed else ch
            if len(k) < 6:
                continue
            P = np.array([self.vert[q][0] for q in k])
            z = np.array([self.vert[q][1] for q in k])
            fr = np.array([self.vert[q][3] for q in k])
            Q, zq = P.copy(), z.copy()
            for _ in range(6):
                X = np.column_stack([Q, zq])
                a, b = np.roll(X, 1, axis=0), np.roll(X, -1, axis=0)
                X = 0.5 * X + 0.25 * (a + b)
                if not closed:
                    X[0], X[-1] = (*Q[0], zq[0]), (*Q[-1], zq[-1])
                Q, zq = X[:, :2], X[:, 2]
            t = np.roll(P, -1, axis=0) - np.roll(P, 1, axis=0)
            t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
            n = np.column_stack([t[:, 1], -t[:, 0]])          # outwards
            D = Q - P
            o = (D * n).sum(axis=1)
            o2 = np.clip(o, np.where(fr > -0.6, -0.08, -0.4), 0.4)
            D += n * (o2 - o)[:, None]
            ln = np.linalg.norm(D, axis=1, keepdims=True)
            Q = P + D * np.minimum(1.0, 0.45 * self.cell / np.maximum(ln, 1e-9))
            for q, p, h in zip(k, Q.tolist(), np.clip(zq, z - 0.1, z + 0.1).tolist()):
                v = self.vert[q]
                self.vert[q] = (tuple(p), h, v[2], v[3])

    def _trace(self):
        if not self.n or not len(self.cells):
            self.polys, self.chains, self.vert = [], [], {}
            return []
        self.polys, edges = self.polygons()
        nxt = {}
        for a, b in edges:
            nxt.setdefault(a, []).append(b)
        heads = set(nxt) - {b for _, b in edges}
        out = []
        for start in [*sorted(heads, key=str), *list(nxt)]:
            if not nxt.get(start):
                continue
            chain = [start]
            while nxt.get(chain[-1]):
                chain.append(nxt[chain[-1]].pop())
                if chain[-1] == start:
                    break
            if len(chain) > 2:
                out.append(chain)
        self.chains = out
        return out

    def owner(self, key):
        """(strip, point of the strip, side 0 left / 1 right, is it the strip's end) nearest to an outline vertex."""
        k = key[1] if isinstance(key, tuple) else key
        return int(self.of[k]), int(self.at[k] // 4), int(self.at[k] % 2), bool(self.at[k] & 2)


def _inside(q, P):
    """Which points lie in the polygon P."""
    out = np.zeros(len(q), bool)
    a, b = P, np.roll(P, -1, axis=0)
    for (x0, y0), (x1, y1) in zip(a, b):
        c = (y0 > q[:, 1]) != (y1 > q[:, 1])
        if c.any():
            out[c] ^= q[c, 0] < x0 + (q[c, 1] - y0) * (x1 - x0) / (y1 - y0)
    return out


def _calm(mask, XY, reach=3.0):
    """mask without its frayed edge: a point stays only where most of its neighbourhood is of its kind."""
    cells = {}
    for i, q in enumerate(np.floor(XY / reach).astype(int).tolist()):
        cells.setdefault(tuple(q), []).append(i)
    out = mask.copy()
    for i in np.flatnonzero(mask):
        q = np.floor(XY[i] / reach).astype(int)
        js = np.array([j for a in (-1, 0, 1) for b in (-1, 0, 1) for j in cells.get((q[0] + a, q[1] + b), ())])
        js = js[np.hypot(*(XY[js] - XY[i]).T) < reach]
        out[i] = mask[js].mean() > 0.6
    return out


def fill(F: Field, mesh: Mesh, surf=None, mat="pave_asphalt", cover=True):
    """The deck between the carriageways and under the tracks -> m2. surf(P, near): heights of the drawn
    carriageways; cover: nothing where a carriageway lies."""
    if not F.n:
        return 0.0
    if surf is not None:                      # the platform joins the carriageways as they are drawn
        k = np.flatnonzero(F.froad > -0.6)
        h = surf(F.node[k] * F.cell, F.z[k])
        ok = np.isfinite(h) & (np.abs(h - F.z[k]) < LEVEL)
        F.z[k[ok]] = h[ok] - np.where(F.froad[k[ok]] > 0, SINK, 0.0)
    if not hasattr(F, "polys"):
        F.outline()
    part, area, ids = mesh.part(mat), 0.0, {}
    for poly in F.polys:
        V = [F.vert[k] for k in poly]
        if cover and min(v[3] for v in V) > COVER:
            continue
        for k, v in zip(poly, V):
            if k not in ids:
                ids[k] = len(part.positions)
                (x, y), z = v[0], v[1]
                part.positions.append((x, y, z))
                part.normals.append((0.0, 0.0, 1.0))
                part.uvs.append((x / 4, y / 4))
        p = np.array([v[0] for v in V])
        area += 0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1)))
        for m in range(1, len(poly) - 1):
            part.indices.append((ids[poly[0]], ids[poly[m]], ids[poly[m + 1]]))
    return area


INSIDE = np.array([[1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1],
                   [4, 1, 1], [1, 4, 1], [1, 1, 4]], float)
INSIDE /= INSIDE.sum(axis=1, keepdims=True)
CLOSE = np.array([(a, b, 8 - a - b) for a in range(9) for b in range(9 - a)], float) / 8


def settle(part, height, gap=0.01, most=0.3, passes=4, at=INSIDE):
    """Asphalt never lies on top of what covers it: triangles of part coming through the surface height(P, near)
    go down until they are gap under it, at most `most` metres. -> number of points moved."""
    V = np.array(part.positions, float).reshape(-1, 3)
    T = np.asarray(part.indices, int).reshape(-1, 3)
    if not len(T):
        return 0
    n = V[T]
    T = T[np.abs(np.cross(n[:, 1] - n[:, 0], n[:, 2] - n[:, 0])[:, 2]) > 1e-6]
    z0, first = V[:, 2].copy(), None
    for _ in range(passes):
        Q = np.einsum("sk,tkd->tsd", at, V[T])
        z = Q[..., 2]
        if first is None:
            h = height(Q[..., :2].reshape(-1, 2), z.ravel()).reshape(z.shape)
            near = (np.isfinite(h) & (np.abs(h - z) < most)).any(axis=1)
            T, h, z, first = T[near], h[near], z[near], True
            h = np.where(np.abs(h - z) < most, h, np.nan)
        need = np.where(np.isfinite(h), z - (h - gap), 0.0).max(axis=1, initial=0.0)
        if not (need > 1e-3).any():
            break
        down = np.zeros(len(V))
        np.maximum.at(down, T.ravel(), np.repeat(np.maximum(need, 0.0), 3))
        V[:, 2] = np.maximum(V[:, 2] - down, z0 - most)
    moved = int((V[:, 2] < z0 - 1e-3).sum())
    if moved:
        part.positions = [tuple(p) for p in V.tolist()]
    return moved


def _simplify(p, tol):
    """Douglas-Peucker over points (n, k): kept indices."""
    keep = np.zeros(len(p), bool)
    keep[[0, -1]] = True
    stack = [(0, len(p) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        d = p[b] - p[a]
        L = float(d @ d)
        q = p[a + 1:b] - p[a]
        t = np.clip(q @ d / L, 0, 1)[:, None] if L > 1e-12 else np.zeros((len(q), 1))
        e = np.linalg.norm(q - t * d, axis=1)
        k = int(e.argmax())
        if e[k] > tol:
            keep[a + 1 + k] = True
            stack += [(a, a + 1 + k), (a + 1 + k, b)]
    return np.flatnonzero(keep)


def _tidy(mask, s, least, closed):
    """Runs of mask shorter than `least` m flipped (closed chains: over the seam)."""
    m = mask.copy()
    n = len(m)
    if m.all() or not m.any():
        return m
    if closed:
        r = int(np.flatnonzero(m[1:] != m[:-1])[0]) + 1
        ds = np.diff(s)
        ds = np.r_[ds, 0.0][:n]
        m, ds = np.roll(m, -r), np.roll(ds, -r)
        s = np.r_[0.0, np.cumsum(ds)][:n]
    edges = np.r_[0, np.flatnonzero(m[1:] != m[:-1]) + 1, n]
    for a, b in zip(edges[:-1], edges[1:]):
        if s[min(b, n - 1)] - s[a] < least:
            m[a:b] = ~m[a:b]
    return np.roll(m, r) if closed else m


def _offset(p, d, closed):
    """p moved by d to its right (outwards), corners mitred."""
    e = np.diff(p, axis=0)
    e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)
    n = np.column_stack([e[:, 1], -e[:, 0]])
    a = np.vstack([n[-1:] if closed else n[:1], n])
    b = np.vstack([n, n[:1] if closed else n[-1:]])
    m = a + b
    m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
    c = np.maximum((m * b).sum(axis=1), 0.5)
    return p + m * (d / c)[:, None], m


def shell(F: Field, mesh: Mesh, goes_on, ground, steel=None, mats=None, over=None, railing=True, keep_off=None) -> dict:
    """Parapets, faces and undersides. goes_on(P, z) -> bool: a drivable surface that is no deck carries on there.
    ground(P) -> heights. over(P, z) -> highest carriageway under a deck point (-inf: none). steel: list that takes the
    lines (points, heights, outward) of the edges with a guard rail. keep_off: bridges.RailIndex of tracks below."""
    from .validate import WALL_HEAD
    mats = mats or {}
    st = {"wall": 0.0, "pieces": 0, "area": 0.0}
    if not F.n or not len(F.cells):
        return st
    if not hasattr(F, "polys"):
        F.outline()
    kinds = [s.kind for s in F.strips]
    # undersides: solid where the deck lies low, thin over a street
    keys = list(F.vert)
    at = {k: i for i, k in enumerate(keys)}
    XY = np.array([F.vert[k][0] for k in keys])
    Z = np.array([F.vert[k][1] for k in keys])
    B = np.minimum(np.array([F.vert[k][2] for k in keys]), Z - 0.3)
    own = [F.owner(k) for k in keys]
    G = ground(XY)
    road = over(XY, Z) if over is not None else np.full(len(XY), -np.inf)
    free = ~np.isfinite(road)
    if keep_off:                              # (tracks that pass under it; its own lie at its level)
        free &= ~(keep_off.hits(XY) & (Z - np.where(np.isfinite(G), G, Z) > 3.0))
    low = np.array([SOLID[kinds[o[0]]] for o in own])
    solid = _calm(_calm(free & np.isfinite(G) & (Z - G < low), XY), XY)
    B = np.where(solid, np.minimum(B, G - 0.4), B)
    need = road + WALL_HEAD + 0.05
    B = np.where(free, B, np.maximum(B, np.minimum(Z - 0.3, need)))
    stone = np.array([F.strips[o[0]].style[o[2]] == "stone" for o in own])
    for poly in F.polys:
        i = [at[k] for k in poly]
        if solid[i].all():
            continue
        mat = "irl_plinth" if stone[i[0]] else mats.get("slab", "irl_concrete")
        p = np.column_stack([XY[i], B[i]])
        n = np.cross(p[1] - p[0], p[2] - p[0])
        ln = np.linalg.norm(n)
        n = -n / ln if ln > 1e-9 else np.array([0, 0, -1.0])
        if n[2] > 0:
            n = -n
        part = mesh.part(mat)
        b = len(part.positions)
        part.positions += [tuple(v) for v in p.tolist()]
        part.normals += [tuple(n.tolist())] * len(p)
        part.uvs += [(v[0] / 4, v[1] / 4) for v in p.tolist()]
        part.indices += [(b, b + m + 1, b + m) for m in range(1, len(p) - 1)]
        st["area"] += 1
    for chain in F.chains:
        closed = chain[0] == chain[-1]
        i = np.array([at[k] for k in chain])
        P, z, b = XY[i], Z[i], B[i]
        keep = np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 0.02]
        keep[-1] = True
        i, P, z, b = i[keep], P[keep], z[keep], b[keep]
        if len(i) < 3:
            continue
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        _, m = _offset(P, 0.0, closed)
        on = np.zeros(len(P), bool)
        so = [own[k] for k in i]
        for d in (0.35, 0.8):
            q = P + m * d
            on |= goes_on(q, z)
            # (at the end of a deck: does the street run on? Its corners are a little wider than the street)
            e = np.flatnonzero([o[3] for o in so])
            if len(e):
                C = np.array([F.strips[so[k][0]].P[so[k][1]] for k in e])
                T = np.array([F.strips[so[k][0]].tangent(so[k][1]) for k in e])
                nrm = np.column_stack([-T[:, 1], T[:, 0]])
                lat = ((P[e] - C) * nrm).sum(axis=1)
                on[e] |= goes_on(P[e] + m[e] * d - nrm * (0.4 * lat)[:, None], z[e])
        kind = np.array([kinds[o[0]] for o in so])
        gz = ground(P + m * 0.6)
        drop = z - np.where(np.isfinite(gz), gz, z - 9.0)
        no = np.array([F.strips[o[0]].no[o[1], o[2]] for o in so])
        wall = ~on & ~no & ((kind == "road") | (drop > LOW_DROP))
        wall = _tidy(_tidy(wall, s, 1.2, closed), s, MIN_WALL, closed) & ~no
        style = np.array([F.strips[o[0]].style[o[2]] or o_k for o, o_k in zip(so, kind)])
        style = np.array([f"{a} {c}" for a, c in zip(style, kind)])
        for st_ in set(style.tolist()):       # (one kind of edge for a while, not a post of another)
            style[_tidy(style == st_, s, 6.0, closed) & (style != st_)] = st_
        _edge(mesh, P, z, b, s, wall, style, closed, steel, mats, railing, st)
    if steel is not None and hasattr(steel, "edges"):
        for si, sp in enumerate(F.strips):
            for c, side in enumerate((1.0, -1.0)):
                if sp.road >= 0 and sp.style[c] == "steel":
                    steel.edges.add((sp.road, side))
    return st


def _edge(mesh, P, z, b, s, wall, style, closed, steel, mats, railing, st):
    from . import guardrails
    n = len(P)
    seg_w = wall[:-1] & wall[1:]
    cut = np.flatnonzero((seg_w[1:] != seg_w[:-1]) | (style[1:-1] != style[:-2])) + 1
    if closed and len(cut):                   # start at a change, not in the middle of a wall
        r = int(cut[0])
        idx = np.r_[np.arange(r, n - 1), np.arange(0, r + 1)]
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P[idx], axis=0), axis=1))]
        P, z, b, wall, style = P[idx], z[idx], b[idx], wall[idx], style[idx]
        seg_w = wall[:-1] & wall[1:]
        cut = np.flatnonzero((seg_w[1:] != seg_w[:-1]) | (style[1:-1] != style[:-2])) + 1
        closed = False
    bounds = np.r_[0, cut, n - 1]
    for a, e in zip(bounds[:-1], bounds[1:]):
        if e <= a:
            continue
        k = np.arange(a, e + 1)
        k = k[_simplify(np.column_stack([P[k], z[k], b[k] * 0.4]), 0.035)]
        how, kd = str(style[a]).split()
        mat = "irl_plinth" if how == "stone" else mats.get("wall", "irl_concrete")
        p, zt, zb, sk = P[k], z[k], b[k], s[k]
        ring = closed and a == 0 and e == n - 1
        if not seg_w[a]:
            _wallface(mesh, mat, p, zb, zt, sk, 1.0)
            continue
        w = WIDTH[kd]
        h = guardrails.EDGE_BEAM if how == "steel" else 1.0 if how == "stone" else HEIGHT[kd]
        q, m = _offset(p, w, ring)
        top = zt + h
        _wallface(mesh, mat, q, zb, top, sk, 1.0)
        _wallface(mesh, mat, p, np.maximum(zt - 0.15, zb), top, sk, -1.0)
        for i in range(len(p) - 1):
            R._face(mesh, mat, [(*p[i], top[i]), (*p[i + 1], top[i + 1]), (*q[i + 1], top[i + 1]), (*q[i], top[i])], (0, 0, 1),
                    [(sk[i] / 2, 0), (sk[i + 1] / 2, 0), (sk[i + 1] / 2, 0.2), (sk[i] / 2, 0.2)])
            # (the parapet hangs over the edge of the underside)
            R._face(mesh, mat, [(*p[i], zb[i]), (*p[i + 1], zb[i + 1]), (*q[i + 1], zb[i + 1]), (*q[i], zb[i])], (0, 0, -1),
                    [(sk[i] / 2, 0), (sk[i + 1] / 2, 0), (sk[i + 1] / 2, 0.2), (sk[i] / 2, 0.2)])
        if not ring:
            for i, j in ((0, 1), (-1, -2)):
                t = p[i] - p[j]
                R._face(mesh, mat, [(*p[i], zb[i]), (*q[i], zb[i]), (*q[i], top[i]), (*p[i], top[i])], (t[0], t[1], 0.0),
                        [(0, zb[i] / 2), (0.15, zb[i] / 2), (0.15, top[i] / 2), (0, top[i] / 2)])
        if railing and kd == "road" and how == "concrete":
            r, _ = _offset(p, 0.12, ring)
            for i in range(len(p) - 1):
                f = [(*r[i], top[i]), (*r[i + 1], top[i + 1]), (*r[i + 1], top[i + 1] + R.RAIL), (*r[i], top[i] + R.RAIL)]
                nn = np.array([r[i + 1][1] - r[i][1], r[i][0] - r[i + 1][0], 0.0])
                for sg in (1.0, -1.0):
                    R._face(mesh, "irl_d_railing", f, nn * sg, [(sk[i], 0), (sk[i + 1], 0), (sk[i + 1], 1), (sk[i], 1)])
        if how == "steel" and steel is not None:
            f = np.arange(a, e + 1)
            g, m = _offset(P[f], guardrails.OFF - R.SKIRT, False)
            steel.append((g, z[f], m))
        st["wall"] += float(sk[-1] - sk[0])
        st["pieces"] += 1


def _wallface(mesh, mat, p, lo, hi, s, sign):
    for i in range(len(p) - 1):
        if max(hi[i] - lo[i], hi[i + 1] - lo[i + 1]) < 0.01:
            continue
        n = np.array([p[i + 1][1] - p[i][1], p[i][0] - p[i + 1][0], 0.0]) * sign
        R._face(mesh, mat, [(*p[i], lo[i]), (*p[i + 1], lo[i + 1]), (*p[i + 1], hi[i + 1]), (*p[i], hi[i])], n,
                [(s[i] / 2, lo[i] / 2), (s[i + 1] / 2, lo[i + 1] / 2), (s[i + 1] / 2, hi[i + 1] / 2), (s[i] / 2, hi[i] / 2)])


def level_test(lanes, meshes=(), tol=LOW_DROP):
    """goes_on for shell: a carriageway (validate.Carriageways) or a triangle of the meshes at the level of the deck."""
    from .signage import DrawnSurface
    surf = [DrawnSurface(None, None, meshes=[m]) for m in meshes if m is not None and not m.is_empty()]

    def test(P, z):
        out = np.zeros(len(P), bool)
        for c in lanes:
            pr = c._pairs(P, z - 3.0, z + 3.0) if c and len(P) else None
            if pr is not None:
                np.logical_or.at(out, pr[0], np.abs(pr[2] - z[pr[0]]) < LEVEL)
        for s in surf:
            k = np.flatnonzero(~out)
            if len(k):
                out[k] = np.abs(np.nan_to_num(s.height(P[k], z[k]), nan=1e6) - z[k]) < tol
        return out
    return test


def lane_below(cw):
    """over for shell: the highest carriageway passing under a deck point (-inf: none)."""
    def test(P, z):
        out = np.full(len(P), -np.inf)
        pr = cw._pairs(P, z - 60.0, z) if cw and len(P) else None
        if pr is not None:
            k = pr[2] < z[pr[0]] - 1.5
            np.maximum.at(out, pr[0][k], pr[2][k])
        return out
    return test
