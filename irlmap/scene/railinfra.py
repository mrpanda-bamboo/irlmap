"""What stands beside and above the tracks: overhead lines (masts, portals, contact and messenger wires for
the railway; span wires between houses or poles for trams), station platforms, parked wagons and buffer
stops. A track alone looked like a model railway without its scenery; Zürich's yards were empty gravel.

Heights come from the rails as built (`RailTop` samples the rail-head triangles), so everything fits tracks
on the ground, flush in streets and on viaducts, and nothing hangs over tracks that were left out."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

from .. import textures as tex
from ..mesh import Mesh, triangulate
from . import roads as R
from . import signage as S
from .railways import KINDS

CONTACT = 5.5            # m contact wire above the rail head
SYSTEM = 1.4             # m messenger wire above the contact wire at a support
SAG = 0.8                # m the messenger hangs lower in the middle of a span
SPAN = 52.0              # m between supports on straight track (less in curves)
TRAM_SPAN = 30.0
MAST_OFF = 3.0           # m mast axis from the track axis
MAST_GAP = 5.2           # m between two track axes: enough room for a mast between them
PORTAL_MAX = 45.0        # m: wider groups get masts in their widest gap
WIRE_STEP = 8.0
LOW = 4.0                # m: the lowest contact wire (under road bridges); lower: no wire there
PLATFORM_H = 0.55        # m platform edge above the rail head (P55)
PLATFORM_OFF = 1.68      # m platform edge from the track axis
STEP = 2.0


class RailTop:
    """Height of the built rail heads near a point (1 m cells; lowest and highest, for tracks above tracks)."""

    def __init__(self, meshes, mats=("rl_head", "rl_tram")):
        P = []
        for m in meshes:
            for mat in mats:
                part = m.parts.get(mat) if m is not None else None
                if part is None or not part.indices:
                    continue
                V, I = np.asarray(part.positions, float), np.asarray(part.indices, int)
                a = np.concatenate([V[I[:, 0]], V[I[:, 1]], V[I[:, 2]]])
                b = np.concatenate([V[I[:, 1]], V[I[:, 2]], V[I[:, 0]]])
                n = np.maximum(np.ceil(np.linalg.norm(b - a, axis=1) / 0.8).astype(int), 1)
                k = np.repeat(np.arange(len(a)), n)
                f = (np.arange(len(k)) - np.repeat(np.cumsum(n) - n, n)) / n[k]
                P.append(a[k] + (b - a)[k] * f[:, None])
        self.ok = bool(P)
        if not P:
            return
        P = np.concatenate(P)
        key = self._key(np.floor(P[:, :2]).astype(np.int64))
        o = np.argsort(key, kind="stable")
        key, z = key[o], P[o, 2]
        at = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
        self.keys, self.lo, self.hi = key[at], np.minimum.reduceat(z, at), np.maximum.reduceat(z, at)

    @staticmethod
    def _key(c):
        return (c[..., 0] + 100000) * 1000000 + (c[..., 1] + 100000)

    def height(self, pts, high=False):
        pts = np.atleast_2d(np.asarray(pts, float))
        out = np.full(len(pts), np.nan)
        if not self.ok:
            return out
        c = np.floor(pts).astype(np.int64)
        for dx in (0, -1, 1):
            for dy in (0, -1, 1):
                k = self._key(c + (dx, dy))
                i = np.minimum(np.searchsorted(self.keys, k), len(self.keys) - 1)
                z = np.where(self.keys[i] == k, (self.hi if high else self.lo)[i], np.nan)
                out = np.fmax(out, z) if high else np.fmin(out, z)
        return out


class _Grid:
    """Points in square cells: which ones lie near p."""

    def __init__(self, cell):
        self.cell, self.d = cell, {}

    def add(self, p, item):
        self.d.setdefault((math.floor(p[0] / self.cell), math.floor(p[1] / self.cell)), []).append(item)

    def near(self, p, r):
        c = self.cell
        for i in range(math.floor((p[0] - r) / c), math.floor((p[0] + r) / c) + 1):
            for j in range(math.floor((p[1] - r) / c), math.floor((p[1] + r) / c) + 1):
                yield from self.d.get((i, j), ())


class _Houses:
    """Building outlines: is a point inside one, and where does a ray meet a wall."""

    def __init__(self, rings):
        self.rings = [np.asarray(r, float)[:, :2] for r in rings if len(r) >= 3]
        self.g = _Grid(32.0)
        for k, r in enumerate(self.rings):
            lo, hi = np.floor(r.min(axis=0) / 32).astype(int), np.floor(r.max(axis=0) / 32).astype(int)
            for i in range(lo[0], hi[0] + 1):
                for j in range(lo[1], hi[1] + 1):
                    self.g.d.setdefault((i, j), []).append(k)

    def inside(self, p):
        for k in set(self.g.near(p, 0.0)):
            r = self.rings[k]
            a, b = r, np.roll(r, -1, axis=0)
            c = (a[:, 1] > p[1]) != (b[:, 1] > p[1])
            if c.any():
                x = a[c, 0] + (p[1] - a[c, 1]) / (b[c, 1] - a[c, 1]) * (b[c, 0] - a[c, 0])
                if np.count_nonzero(x > p[0]) % 2:
                    return True
        return False

    def ray(self, p, d, reach):
        """Distance from p along d (unit) to the first wall, or None."""
        best = None
        for k in set(self.g.near(p + d * reach / 2, reach / 2 + 1)):
            a = self.rings[k]
            e = np.roll(a, -1, axis=0) - a
            den = d[0] * e[:, 1] - d[1] * e[:, 0]
            ok = np.abs(den) > 1e-9
            w = a - p
            with np.errstate(all="ignore"):
                t = (w[:, 0] * e[:, 1] - w[:, 1] * e[:, 0]) / den
                u = (w[:, 0] * d[1] - w[:, 1] * d[0]) / den
            hit = ok & (t > 0) & (t < reach) & (u >= 0) & (u <= 1)
            if hit.any() and (best is None or t[hit].min() < best):
                best = float(t[hit].min())
        return best


def _yes(tags, key):
    return tags.get(key) not in (None, "no")


class _Track:
    pass


def _collect(ways, top, houses):
    """The built stretches of every track in the open: points every 2 m with the rail-head height."""
    out = []
    for w in ways:
        t = w.tags
        kind = t.get("railway")
        if kind not in KINDS or len(w.pts) < 2 or _yes(t, "tunnel") or t.get("covered") == "yes":
            continue
        pts = R.resample(np.asarray(w.pts, float), STEP)
        if len(pts) < 3:
            continue
        z = top.height(pts, high=_yes(t, "bridge"))
        ok = np.isfinite(z)
        if ok.sum() < 3:
            continue
        # (short gaps, where a track crosses a road at another level, are bridged by the wires)
        k = np.flatnonzero(ok)
        zi = np.interp(np.arange(len(pts)), k, z[k])
        gap = np.array([k[min(np.searchsorted(k, i), len(k) - 1)] - k[max(np.searchsorted(k, i, "right") - 1, 0)]
                        for i in range(len(pts))])
        good = ok | ((gap > 0) & (gap <= 12))
        good &= ~np.array([houses.inside(p) for p in pts])
        # (a jump in height is a rail of another level picked up: no wire dives from a viaduct to the street)
        jump = np.abs(np.diff(zi)) > 0.12 * STEP
        good[:-1] &= ~jump
        good[1:] &= ~jump
        d = np.gradient(pts, axis=0)
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        T = _Track()
        T.id, T.tags, T.tram, T.pts, T.z, T.rail, T.good, T.dir = w.id, t, kind == "tram", pts, zi, ok, good, d
        T.left = np.column_stack([-d[:, 1], d[:, 0]])
        T.wire = (kind == "tram" and t.get("electrified") != "no") or t.get("electrified") in ("contact_line", "yes")
        out.append(T)
    return out


def _tube(mesh, mat, a, b, r=0.03, sides=3):
    """A thin bar between two points in space (closed all round, no caps)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    L = np.linalg.norm(d)
    if L < 1e-4:
        return
    d = d / L
    u = np.cross(d, (0.0, 0.0, 1.0) if abs(d[2]) < 0.9 else (1.0, 0.0, 0.0))
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    ang = [2 * math.pi * k / sides for k in range(sides)]
    o = [u * math.cos(x) * r + v * math.sin(x) * r for x in ang]
    part = mesh.part(mat)
    for k in range(sides):
        p, q = o[k], o[(k + 1) % sides]
        n = (p + q) / max(np.linalg.norm(p + q), 1e-9)
        base = len(part.positions)
        quad = [a + p, a + q, b + q, b + p]
        flip = np.dot(np.cross(quad[1] - quad[0], quad[2] - quad[0]), n) < 0
        part.positions += [tuple(map(float, x)) for x in quad]
        part.normals += [tuple(map(float, n))] * 4
        part.uvs += [(0.0, 0.0), (0.1, 0.0), (0.1, 1.0), (0.0, 1.0)]
        part.indices += [(base, base + 2, base + 1), (base, base + 3, base + 2)] if flip \
            else [(base, base + 1, base + 2), (base, base + 2, base + 3)]


def _mast(mesh, p, z0, z1, w=0.24):
    S._pole(mesh, np.asarray(p, float), z0, z1, w=w, mat="cat_mast")


def _cantilever(mesh, mast, axis, z):
    """Bracket from a mast to the wires over the track axis (tube arm, diagonal, registration arm)."""
    m, c = np.asarray(mast, float), np.asarray(axis, float)
    hi, lo = z + CONTACT + SYSTEM, z + CONTACT
    _tube(mesh, "cat_mast", (*m, hi + 0.35), (*c, hi + 0.02), 0.035)
    _tube(mesh, "cat_mast", (*m, lo + 0.35), (*c, hi), 0.04)
    e = m + (c - m) * 0.35
    _tube(mesh, "cat_mast", (*e, lo + 0.35 + 0.35 * (SYSTEM - 0.35)), (*c, lo + 0.03), 0.025)


def _portal(mesh, a, b, za, zb, tracks):
    """Lattice beam between two masts, with a hanger over every electrified track."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = float(np.linalg.norm(b - a))
    hi = CONTACT + SYSTEM + 1.5
    at = lambda f, h: (*(a + (b - a) * f), za + (zb - za) * f + h)  # noqa: E731
    for h in (hi, hi - 0.75):
        _tube(mesh, "cat_mast", at(0, h), at(1, h), 0.06, 4)
    n = max(2, int(round(L / 1.6)))
    for k in range(n):
        h0, h1 = (hi, hi - 0.75) if k % 2 else (hi - 0.75, hi)
        _tube(mesh, "cat_mast", at(k / n, h0), at((k + 1) / n, h1), 0.03)
    for c, z in tracks:
        f = float(np.dot(c - a, b - a)) / L ** 2
        _tube(mesh, "cat_mast", at(f, hi - 0.75), (*c, z + CONTACT + SYSTEM), 0.04)
        side = c + (b - a) / L * 0.9
        _tube(mesh, "cat_mast", (*side, z + CONTACT + 0.4), (*c, z + CONTACT + 0.03), 0.02)
        _tube(mesh, "cat_mast", (*side, z + CONTACT + 0.4), (*side, z + hi - 0.75), 0.03)


class _Supports:
    """Supports made so far, per track (a support belongs to the track whose axis it is on)."""

    def __init__(self):
        self.g = _Grid(64.0)

    def add(self, p, d):
        self.g.add(p, (float(p[0]), float(p[1]), float(d[0]), float(d[1])))

    def dist(self, p, d, reach):
        best = reach
        for x, y, dx, dy in self.g.near(p, reach):
            rx, ry = x - p[0], y - p[1]
            al = abs(rx * d[0] + ry * d[1])
            if al < best and abs(rx * d[1] - ry * d[0]) < 1.6 + 0.02 * al + al * al / 600.0:
                best = al
        return best


def _abreast(grid, p, d, z, reach):
    """Tracks crossing the line square to a track at p: [(offset to the left, point, rail z, electrified)]."""
    n = np.array([-d[1], d[0]])
    hit = []
    for q, qd, qz, wire, _ in grid.near(p, reach):
        r = q - p
        al = r[0] * d[0] + r[1] * d[1]
        if abs(al) > 1.05 or abs(qd[0] * d[0] + qd[1] * d[1]) < 0.9 or abs(qz - z) > 1.2:
            continue
        off = float(r @ n)
        if abs(off) <= reach:
            hit.append((off, wire, qz))
    hit.sort(key=lambda h: h[0])
    out = []
    for off, wire, qz in hit:
        if out and off - out[-1][0] < 1.0:
            if wire and not out[-1][3]:
                out[-1] = (out[-1][0], out[-1][1], out[-1][2], True)
            continue
        out.append((off, p + n * off, qz, wire))
    return out


def _bands(tr):
    """Groups of tracks with no room for a mast between them; very wide ones split at their widest gap."""
    out, cur = [], [tr[0]]
    for t in tr[1:]:
        if t[0] - cur[-1][0] >= MAST_GAP:
            out.append(cur)
            cur = []
        cur.append(t)
    out.append(cur)
    k = 0
    while k < len(out):
        g = out[k]
        if g[-1][0] - g[0][0] > PORTAL_MAX:
            gaps = [b[0] - a[0] for a, b in zip(g, g[1:])]
            i = int(np.argmax(gaps))
            if gaps[i] >= 4.4:
                out[k:k + 1] = [g[:i + 1], g[i + 1:]]
                continue
        k += 1
    return out


def _off_tracks(grid, p, z, room=1.9):
    """No track of any kind at this level within room of p (masts stood on sidings the row was not built for)."""
    return not any(abs(o[2] - z) < 2.5 and np.hypot(*(o[0] - p)) < room for o in grid.near(p, room + 0.1))


def _heavy(mesh, tracks, grid, roads, index, ground, houses, every=None):
    every = every or grid
    sup = _Supports()
    masts = _Grid(16.0)
    n_masts = n_portals = 0

    def mast_at(p0, n, sgn, off, gap, z, raised):
        """A free place for a mast beside the outermost track (offset off), or one that stands there already."""
        room = [gap / 2] if gap is not None and gap < 2 * MAST_OFF else \
            ([2.25] if raised else [MAST_OFF, 3.4, 4.0, 5.0, 6.5])
        for m in room:
            p = p0 + n * (off + sgn * m)
            for q in masts.near(p, 1.5):
                if np.hypot(*(q - p)) < 1.5:
                    return q, False
            g = ground(*p)
            if not _off_tracks(every, p, z):
                continue
            if g is None or houses.inside(p) or (not raised and not S._clear(roads, index, p, 0.6, z=float(g), height=0.8)):
                continue
            if S.SPACE is not None and S.SPACE.ceiling([p], [z], side=0.6, above=1.0)[0] < z + CONTACT + SYSTEM + 1.8:
                continue                  # (a mast never goes through the street above)
            if not raised and abs(float(g) - z) > 3.0:
                continue
            return p, True
        return None, False

    order = sorted((T for T in tracks if T.wire and not T.tram), key=lambda T: (bool(T.tags.get("service")), -len(T.pts)))
    for T in order:
        head = np.unwrap(np.arctan2(T.dir[:, 1], T.dir[:, 0]))
        curv = np.abs(np.convolve(np.gradient(head, STEP), np.ones(15) / 15, "same"))
        for i in range(len(T.pts)):
            if not (T.good[i] and T.rail[i]):
                continue
            p, d, z = T.pts[i], T.dir[i], T.z[i]
            span = min(SPAN, max(26.0, math.sqrt(8 * 0.55 / max(curv[i], 1e-5))))
            if sup.dist(p, d, span) < span:
                continue
            tr = _abreast(grid, p, d, z, 60.0)
            if not tr:
                continue
            k0 = min(range(len(tr)), key=lambda k: abs(tr[k][0]))
            bands = _bands(tr)
            g = next(b for b in bands if tr[k0] in b)
            b_at = bands.index(g)
            n = np.array([-d[1], d[0]])
            gnd = ground(*p)
            if gnd is None:
                continue
            raised = z - float(gnd) > 2.0
            gl = bands[b_at + 1][0][0] - g[-1][0] if b_at + 1 < len(bands) else None
            gr = g[0][0] - bands[b_at - 1][-1][0] if b_at > 0 else None
            L, new_l = mast_at(p, n, 1.0, g[-1][0], gl, z, raised)
            Rr, new_r = mast_at(p, n, -1.0, g[0][0], gr, z, raised)
            wired = [t for t in g if t[3]]
            tops = []
            if len(g) == 1:
                side = L if L is not None and (not new_l or Rr is None) else Rr if Rr is not None else L
                if side is None:
                    continue
                tops.append((side, new_l if side is L else new_r))
                _cantilever(mesh, side, g[0][1], g[0][2])
            elif len(g) == 2 and L is not None and Rr is not None:
                tops += [(L, new_l), (Rr, new_r)]
                for t, m in ((g[1], L), (g[0], Rr)):
                    if t[3]:
                        _cantilever(mesh, m, t[1], t[2])
            elif L is not None and Rr is not None:
                tops += [(L, new_l), (Rr, new_r)]
                _portal(mesh, Rr, L, g[0][2], g[-1][2], [(t[1], t[2]) for t in wired])
                n_portals += 1
            else:
                continue
            for q, new in tops:
                if new:
                    gz = float(ground(*q))
                    base = z - 0.9 if raised else gz - 0.4
                    _mast(mesh, q, base, z + CONTACT + SYSTEM + (1.6 if len(g) > 2 else 0.6))
                    masts.add(q, q)
                    S._claim(q)
                    n_masts += 1
                elif len(g) > 2:            # (a shorter mast of the neighbouring track carries the beam now)
                    _mast(mesh, q, z + CONTACT + SYSTEM + 0.5, z + CONTACT + SYSTEM + 1.6)
            for t in wired:
                sup.add(t[1], d)
    return sup, n_masts, n_portals


def _in_lane(roads, q, z, room=0.15):
    """A point stands on a carriageway (decks included) of that level."""
    for r in roads:
        if r.z is None or len(r.pts) < 2 or np.abs(r.pts[0] - q).max() > 0.6 * len(r.pts) * R.STEP + r.hw + 5.0 \
                and np.abs(r.pts - q).max(axis=1).min() > r.hw + 2.0:
            continue
        k = int(np.linalg.norm(r.pts - q, axis=1).argmin())
        if np.linalg.norm(r.pts[k] - q) < r.hw + room and abs(float(r.z[k]) - z) < 1.5:
            return True
    return False


def _trams(mesh, tracks, grid, roads, index, ground, houses, dsm, every=None):
    """Span wires across the street every 30 m, from a house wall or a pole on either side."""
    sup = _Supports()
    n_poles = n_walls = 0
    every = every or grid
    poles = _Grid(16.0)

    def anchor(p, n, off, z):
        nonlocal n_poles, n_walls
        # a pole that stands there already carries this wire too (where lines meet there was a forest of them)
        at = p + n * off
        near = [(float(np.hypot(*(q[:2] - at))), q) for q in poles.near(at, 18.0)
                if (q[:2] - at) @ n > 1.5 and abs((q[:2] - at) @ np.array([-n[1], n[0]])) < 9.0 and abs(q[2] - z) < 1.5]
        if near:
            q = min(near, key=lambda k: k[0])[1]
            return (q[0], q[1], z + 7.0)
        wall = houses.ray(p + n * off, n, 20.0)
        g0 = ground(*p)
        raised = g0 is not None and z - float(g0) > 2.0
        if not raised and g0 is None:
            return None
        if wall is not None and wall > 1.6 and not raised and dsm is not None:
            q = p + n * (off + wall)
            inner, g = dsm(*(q + n * 1.5)), ground(*q)
            if g is not None and np.isfinite(inner) and inner - float(g) > 7.0:
                n_walls += 1
                return (*q, z + 6.9)
        end = min(16.0, wall - 0.5) if wall is not None else 16.0
        if raised:           # on a bridge: at the edge of the carriageway (the footway)
            # (only on the outer edge of the whole deck, in its parapet: masts stood between the road and
            # the tram lane, some in the lane)
            at = S.SPACE.edge(p + n * off, n, z) if S.SPACE is not None else None
            if at is None or at[0] > 15.0:
                return None
            q = p + n * (off + at[0] + R.PARAPET[0] / 2)
            if not S._free(q) or S.SPACE._hit(q[None] + n * [[0.0], [0.3], [-0.05]], at[1] - 0.6, z + 7.4, 1).any():
                return None
            if not _off_tracks(every, q, z, 1.7) or _in_lane(roads, q, at[1]):
                return None
            _mast(mesh, q, at[1] - 0.3, z + 7.2, 0.17)
        else:
            q = None
            for t in np.arange(2.0, end, 0.5):
                c = p + n * (off + t)
                g = ground(*c)
                if g is None or abs(float(g) - z) > 2.0 or not S._clear(roads, index, c, 0.45, z=float(g), height=7.4) or houses.inside(c):
                    continue
                if not _off_tracks(every, c, z):
                    continue
                q = c
                break
            if q is None:
                return None
            _mast(mesh, q, float(ground(*q)) - 0.4, z + 7.2, 0.17)
        S._claim(q)
        poles.add(q, np.array([q[0], q[1], z]))
        n_poles += 1
        return (*q, z + 7.0)

    for T in sorted((T for T in tracks if T.wire and T.tram), key=lambda T: -len(T.pts)):
        head = np.unwrap(np.arctan2(T.dir[:, 1], T.dir[:, 0]))
        curv = np.abs(np.convolve(np.gradient(head, STEP), np.ones(9) / 9, "same"))
        for i in range(0, len(T.pts), 2):
            if not (T.good[i] and T.rail[i]):
                continue
            p, d, z = T.pts[i], T.dir[i], T.z[i]
            span = min(TRAM_SPAN, max(12.0, math.sqrt(8 * 0.4 / max(curv[i], 1e-5))))
            if sup.dist(p, d, span) < span:
                continue
            tr = [t for t in _abreast(grid, p, d, z, 9.0) if t[3]]
            if not tr:
                continue
            if S.SPACE is not None and S.SPACE.ceiling([t[1] for t in tr], [z] * len(tr)).min() < z + 7.6:
                continue                  # (under a bridge the wire hangs from the bridge)
            n = np.array([-d[1], d[0]])
            A, B = anchor(p, n, tr[-1][0], z), anchor(p, -n, -tr[0][0], z)
            ends = [e for e in (A, B) if e is not None]
            if not ends:
                continue
            chain = [*([B] if B else [])] + [(*t[1], t[2] + 6.25) for t in tr] + [*([A] if A else [])]
            if len(ends) == 1 and min(math.dist(t[1], ends[0][:2]) for t in tr) > 7.0:
                continue                  # (no 15 m arm across a bridge)
            if len(ends) == 1:        # one side only: a bracket arm instead of a span wire
                far = max(((*t[1], t[2] + 6.25) for t in tr), key=lambda c: math.dist(c, ends[0]))
                _tube(mesh, "cat_mast", ends[0], far, 0.04)
            else:
                for a, b in zip(chain, chain[1:]):
                    _tube(mesh, "cat_wire", a, b, 0.012)
            for t in tr:
                _tube(mesh, "cat_wire", (*t[1], t[2] + 6.25), (*t[1], t[2] + CONTACT + 0.1), 0.012)
                sup.add(t[1], d)
    return sup, n_poles, n_walls


def _wires(mesh, tracks, sup_heavy, sup_tram, roads, index):
    total = 0.0
    for T in tracks:
        if not T.wire:
            continue
        if S.SPACE is not None and S.SPACE.ok:                  # (the undersides as built)
            over = S.SPACE.ceiling(T.pts, T.z) - T.z - 0.25
        else:
            zs, _ = S.surface_at(roads, index, T.pts)
            over = np.where(np.isfinite(zs) & (zs > T.z + 3.5), zs - T.z - 1.6, np.inf)     # room under a road deck
        over = np.array([over[max(0, i - 4):i + 5].min() for i in range(len(over))])
        # (the wire comes down to a low bridge and goes up again at 1:25, no kink into its edge)
        contact = np.minimum(CONTACT, over - 0.12)
        reach = int(CONTACT / (0.04 * STEP))
        low = np.flatnonzero(contact < CONTACT)
        if len(low):
            at = np.arange(len(contact))
            for i in low:
                a, b = max(0, i - reach), i + reach + 1
                contact[a:b] = np.minimum(contact[a:b], max(contact[i], LOW - 0.01) + 0.04 * STEP * np.abs(at[a:b] - i))
            contact[low] = np.minimum(contact[low], over[low] - 0.12)
        ok = T.good & (contact >= LOW)
        for a, b in S_runs(ok):
            idx = np.unique(np.r_[np.arange(a, b, int(WIRE_STEP / STEP)), b - 1,
                                    a + np.flatnonzero(contact[a:b] < CONTACT - 1e-6)])
            if len(idx) < 2:
                continue
            c = [(*T.pts[i], T.z[i] + contact[i]) for i in idx]
            for p, q in zip(c, c[1:]):
                _tube(mesh, "cat_wire", p, q, 0.016)
                total += math.dist(p, q)
            if T.tram:
                continue
            f = np.array([min(1.0, sup_heavy.dist(T.pts[i], T.dir[i], 27.0) / 26.0) for i in idx])
            h = np.minimum(contact[idx] + SYSTEM - SAG * f * (2 - f), np.maximum(over[idx], contact[idx] + 0.1))
            m = [(*T.pts[i], T.z[i] + hh) for i, hh in zip(idx, h)]
            for k, (p, q) in enumerate(zip(m, m[1:])):
                _tube(mesh, "cat_wire", p, q, 0.014)
                _tube(mesh, "cat_wire", c[k], p, 0.007)
    return total


def S_runs(mask):
    e = np.flatnonzero(np.diff(np.r_[0, np.asarray(mask, int), 0]))
    return [(a, b) for a, b in zip(e[::2], e[1::2]) if b - a >= 2]


def _platform_rings(ways, areas):
    for a in areas:
        if "platform" in (a.tags.get("railway"), a.tags.get("public_transport")):
            for r in a.outers:
                yield a.tags, np.asarray(r, float)
    for w in ways:
        t = w.tags
        if "platform" not in (t.get("railway"), t.get("public_transport")) or len(w.pts) < 2:
            continue
        p = np.asarray(w.pts, float)
        if len(p) >= 4 and np.allclose(p[0], p[-1]):
            yield t, p[:-1]
        elif np.linalg.norm(p[-1] - p[0]) > 20:
            try:
                half = min(5.0, max(1.2, float(t.get("width", "3.5")) / 2))
            except ValueError:
                half = 1.75
            d = np.gradient(p, axis=0)
            d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
            n = np.column_stack([-d[:, 1], d[:, 0]]) * half
            yield t, np.vstack([p + n, (p - n)[::-1]])


def _even_top(pts, z, edge, g):
    """One level across a platform: with tracks at different heights on its two sides its top was a ramp from one
    to the other. The side with more track along it counts (equal: the one nearer to the ground g), eased along the
    platform. -> (z, points at the edge of a track of another height)."""
    c = pts - pts.mean(axis=0)
    ax = np.linalg.eigh(c.T @ c)[1][:, -1]
    s, lat = c @ ax, c @ np.array([-ax[1], ax[0]])
    # (a bent platform: its middle line)
    f = np.polynomial.polynomial.Polynomial.fit(s, lat, 2 if len(s) > 8 else 1)
    left = lat > f(s)
    use = np.ones(len(z), bool)
    a, b = edge & left, edge & ~left
    if a.sum() > 1 and b.sum() > 1:
        def line(m):
            o = np.argsort(s[m])
            return np.interp(s, s[m][o], z[m][o])
        if np.median(np.abs(line(a) - line(b))) > 0.25:
            na, nb = a.sum(), b.sum()
            if max(na, nb) < 1.3 * min(na, nb):
                na, nb = -np.median(np.abs(z[a] - g[a])), -np.median(np.abs(z[b] - g[b]))
            use = a if na >= nb else b
    if use.all() and edge.sum() > 3:
        use = edge
    o = np.flatnonzero(use)
    near = np.abs(s[:, None] - s[o][None, :])
    med = np.array([np.median(z[o][d <= max(12.0, np.partition(d, min(2, len(o) - 1))[min(2, len(o) - 1)])]) for d in near])
    w = np.exp(-0.5 * ((s[:, None] - s[None, :]) / 8.0) ** 2)
    top = (w * med[None, :]).sum(axis=1) / w.sum(axis=1)
    return top, np.abs(top - z) > 0.35


def _platforms(mesh, ways, areas, grid, roads, index, ground):
    count = 0
    for tags, ring in _platform_rings(ways, areas):
        lay = tags.get("layer", "0").lstrip("+")
        if _yes(tags, "tunnel") or tags.get("location") == "underground" or lay.startswith("-"):
            continue
        a, b = ring, np.roll(ring, -1, axis=0)
        if np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) < 0:
            ring = ring[::-1]
        n = [max(1, int(np.ceil(np.linalg.norm(q - p) / 8.0))) for p, q in zip(ring, np.roll(ring, -1, axis=0))]
        pts = np.vstack([p + (q - p) * np.arange(m)[:, None] / m for p, q, m in zip(ring, np.roll(ring, -1, axis=0), n)])
        if len(pts) < 4 or len(pts) > 700:
            continue
        z = np.full(len(pts), np.nan)
        edge = np.zeros(len(pts), bool)
        rim = pts.copy()
        for k, p in enumerate(rim):
            best = None
            for q, qd, qz, _, tram in grid.near(p, 14.0):
                if tram:
                    continue
                r = p - q
                al, la = float(r @ qd), float(r[0] * -qd[1] + r[1] * qd[0])
                if abs(al) < 1.6 and (best is None or abs(la) < abs(best[0])):
                    best = (la, qz, np.array([-qd[1], qd[0]]))
            if best is None:
                continue
            z[k] = best[1] + PLATFORM_H
            if abs(best[0]) < 2.6:
                edge[k] = True
                pts[k] = p + best[2] * (math.copysign(PLATFORM_OFF, best[0] or 1.0) - best[0])
        # a railway platform: a good part of its rim lies along a track
        if edge.mean() < 0.2 or np.isfinite(z).sum() < 4:
            continue
        ok = np.flatnonzero(np.isfinite(z))
        for k in np.flatnonzero(~np.isfinite(z)):
            z[k] = z[ok[np.argmin(np.hypot(*(pts[ok] - pts[k]).T))]]
        g = np.array([v if (v := ground(*p)) is not None else np.nan for p in pts], float)
        zs, _ = S.surface_at(roads, index, pts)
        if not np.isfinite(g).all() or np.median(z - g) > 2.5 or np.mean(np.isfinite(zs) & (np.abs(zs - z) < 2.0)) > 0.08:
            continue
        z, off = _even_top(pts, z, edge, g)
        edge &= ~off
        nxt = np.roll(np.arange(len(pts)), -1)
        for i, j, k in triangulate(pts):
            mesh.add_tri("sw_walk", [(*pts[m], z[m]) for m in (i, j, k)], (0, 0, 1), [tuple(pts[m] / 2.0) for m in (i, j, k)])
        for i, j in zip(range(len(pts)), nxt):
            e = pts[j] - pts[i]
            L = np.linalg.norm(e)
            if L < 0.05:
                continue
            out = np.array([e[1], -e[0]]) / L
            lo = (min(z[i] - 1.1, g[i] - 0.3), min(z[j] - 1.1, g[j] - 0.3))
            S._face(mesh, "irl_concrete", [(*pts[i], lo[0]), (*pts[j], lo[1]), (*pts[j], z[j]), (*pts[i], z[i])], (*out, 0.0),
                    [(0, 0), (L / 3, 0), (L / 3, 0.4), (0, 0.4)])
            if edge[i] and edge[j]:           # the white safety line
                q = [(*(pts[k] - out * o), z[k] + 0.012) for k, o in ((i, 0.85), (j, 0.85), (j, 0.97), (i, 0.97))]
                S._face(mesh, "rs_paint", q, (0, 0, 1), [(0, 0), (1, 0), (1, 1), (0, 1)])
        count += 1
    return count


# --- parked wagons ---------------------------------------------------------------------------------
CELL = {"coach": (0, 0, 1, .25), "van": (0, .25, .5, .5), "van2": (.5, .25, 1, .5), "blue": (0, .5, .25, .75),
        "red": (.25, .5, .5, .75), "orange": (.5, .5, .75, .75), "grey": (.75, .5, 1, .75), "tank": (0, .75, .25, 1),
        "roof": (.25, .75, .5, 1), "open": (.5, .75, .75, 1), "stop": (.75, .75, 1, 1)}


def wagon_texture() -> Image.Image:
    W, H = 2048, 1024
    im = Image.new("RGB", (W, H), (90, 90, 90))
    d = ImageDraw.Draw(im)

    def box(name):
        u0, v0, u1, v1 = CELL[name]
        return int(u0 * W), int(v0 * H), int(u1 * W), int(v1 * H)

    x0, y0, x1, y1 = box("coach")
    d.rectangle((x0, y0, x1, y1), fill=(186, 188, 190))
    d.rectangle((x0, y0 + 60, x1, y0 + 150), fill=(38, 42, 48))
    d.rectangle((x0, y1 - 34, x1, y1), fill=(120, 122, 126))
    for k in range(16):
        d.rectangle((x0 + 200 + k * 104, y0 + 70, x0 + 288 + k * 104, y0 + 140), fill=(58, 68, 78))
    for x in (x0 + 60, x1 - 150):
        d.rectangle((x, y0 + 40, x + 90, y1 - 34), fill=(176, 40, 34))
        d.rectangle((x + 18, y0 + 62, x + 72, y0 + 140), fill=(48, 56, 64))
    for name, c in (("van", (168, 172, 176)), ("van2", (112, 66, 48)), ("blue", (38, 74, 122)), ("red", (134, 48, 38)),
                    ("orange", (190, 96, 36)), ("grey", (146, 150, 152)), ("open", (104, 62, 46))):
        x0, y0, x1, y1 = box(name)
        step = 16 if name.startswith("van") is False else 128
        for x in range(x0, x1):
            f = 0.86 + 0.18 * (((x - x0) % step) < step / 2) if step == 16 else 0.8 if (x - x0) % step < 5 else 1.0
            d.line((x, y0, x, y1), fill=tuple(int(min(255, v * f)) for v in c))
        d.rectangle((x0, y0, x1, y0 + 8), fill=tuple(int(v * 0.7) for v in c))
        d.rectangle((x0, y1 - 10, x1, y1), fill=tuple(int(v * 0.6) for v in c))
    for name, c in (("tank", (176, 178, 176)), ("roof", (104, 106, 108))):
        d.rectangle(box(name), fill=c)
    x0, y0, x1, y1 = box("stop")
    st = Image.new("RGB", (x1 - x0, y1 - y0), (224, 224, 220))         # (on its own: stripes ran into the cells beside)
    ds = ImageDraw.Draw(st)
    for k in range(-3, 9, 2):
        ds.polygon([(k * 128, y1 - y0), (k * 128 + 128, y1 - y0), (k * 128 + 256, 0), (k * 128 + 128, 0)], fill=(186, 34, 30))
    im.paste(st, (x0, y0))
    a = np.asarray(im, float) / 255
    n = tex.fbm(1024, 24, 4, 81)
    n = np.concatenate([n, n], axis=1)[..., None]
    v = np.linspace(0, 1, 256)[None].repeat(4, 0).reshape(-1)[:, None, None]
    return tex.rgb(np.clip(a * (0.80 + 0.3 * n) * (1.03 - 0.18 * v), 0, 1))


def _uv(cell, fu0=0.0, fu1=1.0):
    u0, v0, u1, v1 = CELL[cell]
    e = 0.004
    a, b = u0 + e + (u1 - u0 - 2 * e) * fu0, u0 + e + (u1 - u0 - 2 * e) * fu1
    return [(a, v1 - e), (b, v1 - e), (b, v0 + e), (a, v0 + e)]


def _crate(mesh, c, z, d, n, hl, hw, lo, hi, side, end, top="roof", mat="rw_body"):
    """A box on a wagon: c centre, z rail height, half length hl, half width hw, from lo to hi."""
    P = lambda a, b, h: (*(c + d * a + n * b), z + h)  # noqa: E731
    for s in (1.0, -1.0):
        S._face(mesh, mat, [P(-hl * s, hw * s, lo), P(hl * s, hw * s, lo), P(hl * s, hw * s, hi), P(-hl * s, hw * s, hi)],
                (*(n * s), 0.0), _uv(side))
        S._face(mesh, mat, [P(hl * s, -hw * s, lo), P(hl * s, hw * s, lo), P(hl * s, hw * s, hi), P(hl * s, -hw * s, hi)],
                (*(d * s), 0.0), _uv(end, 0.0, 0.3))
    S._face(mesh, mat, [P(-hl, -hw, hi), P(hl, -hw, hi), P(hl, hw, hi), P(-hl, hw, hi)], (0, 0, 1), _uv(top))
    S._face(mesh, mat, [P(-hl, -hw, lo), P(hl, -hw, lo), P(hl, hw, lo), P(-hl, hw, lo)], (0, 0, -1), _uv(top))


def _wagon(mesh, c, z, d, kind, length, rng):
    n = np.array([-d[1], d[0]])
    hl = length / 2
    for s in (-1, 1):                                   # bogies and buffers
        _crate(mesh, c + d * s * (hl - 2.4), z, d, n, 1.35, 1.0, 0.08, 0.95, "roof", "roof", mat="rw_dark")
        for e in (-0.87, 0.87):
            p = c + n * e
            _tube(mesh, "rw_dark", (*(p + d * s * hl), z + 1.05), (*(p + d * s * (hl + 0.55)), z + 1.05), 0.16, 6)
    if kind == "coach":
        _crate(mesh, c, z, d, n, hl, 1.42, 0.75, 3.55, "coach", "grey")
        _crate(mesh, c, z, d, n, hl - 0.05, 1.1, 3.55, 3.95, "roof", "roof")
        return
    _crate(mesh, c, z, d, n, hl, 1.3, 0.92, 1.18, "roof", "roof", mat="rw_dark")
    if kind == "van":
        k = "van" if rng.random() < 0.7 else "van2"
        _crate(mesh, c, z, d, n, hl - 0.1, 1.42, 1.18, 3.75, k, k)
        _crate(mesh, c, z, d, n, hl - 0.12, 1.05, 3.75, 4.1, "roof", "roof")
    elif kind == "box":
        k = max(1, int((length - 0.4) // 6.3))
        for j in range(k):
            if rng.random() < 0.85:
                col = ("blue", "red", "orange", "grey")[int(rng.integers(4))]
                _crate(mesh, c + d * ((j - (k - 1) / 2) * 6.3), z, d, n, 3.03, 1.22, 1.2, 3.8, col, col, top=col)
    elif kind == "open":
        _crate(mesh, c, z, d, n, hl - 0.15, 1.38, 1.18, 3.0, "open", "open", top="open")
    else:                                                # tank wagon
        a, b = c - d * (hl - 0.6), c + d * (hl - 0.6)
        part = mesh.part("rw_body")
        ring = [(math.cos(2 * math.pi * k / 14), math.sin(2 * math.pi * k / 14)) for k in range(15)]
        uv = _uv("tank")
        for (c0, s0), (c1, s1) in zip(ring, ring[1:]):
            base = len(part.positions)
            for p in (a, b):
                for cc, ss in ((c0, s0), (c1, s1)):
                    part.positions.append((*map(float, p + n * cc * 1.4), float(z + 2.6 + ss * 1.4)))
                    part.normals.append((*map(float, n * cc), float(ss)))
                    part.uvs.append(uv[0])
            part.indices += [(base, base + 1, base + 3), (base, base + 3, base + 2)]
            for p, s in ((a, -1.0), (b, 1.0)):
                tri = [(*p, z + 2.6), (*(p + n * c0 * 1.4), z + 2.6 + s0 * 1.4), (*(p + n * c1 * 1.4), z + 2.6 + s1 * 1.4)]
                mesh.add_tri("rw_body", tri if s < 0 else tri[::-1], (*(d * s), 0.0), [uv[0]] * 3)


def _parked(mesh, tracks, grid, roads, index, ground):
    """Wagons on yard, siding and spur tracks: rakes of one or two kinds, clear of points and crossings."""
    n = 0
    for T in tracks:
        if T.tram or T.tags.get("service") not in ("yard", "siding", "spur") or len(T.pts) < 45:
            continue
        rng = np.random.default_rng(T.id % (2 ** 32))
        if rng.random() > (0.6 if T.tags["service"] == "yard" else 0.25):
            continue
        zs, _ = S.surface_at(roads, index, T.pts)
        free = T.good & T.rail & ~(np.isfinite(zs) & (zs < T.z + 5.0))
        for i in range(len(T.pts)):
            if free[i]:
                p, d = T.pts[i], T.dir[i]
                for q, _, qz, _, _ in grid.near(p, 4.0):
                    r = q - p
                    if 0.6 < abs(r[0] * d[1] - r[1] * d[0]) < 3.5 and abs(r @ d) < 2.0 and abs(qz - T.z[i]) < 3.0:
                        free[i] = False
                        break
                g = ground(*p)
                if g is None or T.z[i] - float(g) > 2.0:
                    free[i] = False
        coach = T.wire and rng.random() < 0.45
        kinds = ["coach"] if coach else list(rng.choice(["van", "box", "open", "tank"], 2, replace=False))
        for a, b in S_runs(free):
            s, end = a * STEP + 8.0 + rng.uniform(0, 20), (b - 1) * STEP - 8.0
            left = int(rng.integers(3, 13))
            while left > 0:
                kind = kinds[int(rng.integers(len(kinds)))]
                L = {"coach": 25.0, "van": 21.7, "box": 19.3, "open": 14.0, "tank": 16.0}[kind]
                if s + L > end:
                    break
                e0, e1 = ((s + x) / STEP for x in (2.4, L - 2.4))
                at = lambda f: T.pts[int(f)] + (T.pts[min(int(f) + 1, len(T.pts) - 1)] - T.pts[int(f)]) * (f % 1)  # noqa: E731
                p, q = at(e0), at(e1)
                d = (q - p) / max(np.linalg.norm(q - p), 1e-9)
                _wagon(mesh, (p + q) / 2, float(T.z[int((e0 + e1) / 2)]), d, kind, L - 1.2, rng)
                s, left, n = s + L, left - 1, n + 1
    return n


def _buffers(mesh, tracks, grid, ground, mouths=(), street=None):
    """Buffer stops at dead ends; not where a track goes into a tunnel (mouths: the tunnels' ends). grid: all tracks.
    Trams get one where a siding ends off the carriageways (street(p) -> bool)."""
    n = 0
    for T in tracks:
        for e, s in ((0, -1.0), (-1, 1.0)):
            p, d = T.pts[e], T.dir[e] * s
            if T.tram and (T.tags.get("service") not in ("yard", "siding", "spur") or street is None or street(p) or street(p + d * 2)):
                continue
            if not (T.good[e] and T.rail[e]) or any(ground(*(p + d * k)) is None for k in (6.0, 15.0)):
                continue
            if any(np.hypot(*(p - q)) < 6.0 for q in mouths):
                continue
            # (a track that goes on ahead; one ending beside it is no continuation)
            if any((q - p) @ d > 0.5 and abs((q - p)[0] * d[1] - (q - p)[1] * d[0]) < min(1.6, 0.4 + 0.35 * ((q - p) @ d))
                   for q, *_ in grid.near(p, 7.0) if np.hypot(*(q - p)) < 7.0):
                continue
            m = np.array([-d[1], d[0]])
            c = p - d * 0.6
            _crate(mesh, c, T.z[e], d, m, 0.15, 1.35, 0.75, 1.3, "stop", "stop", top="stop")
            for k in (-0.75, 0.75):
                _crate(mesh, c + m * k + d * 0.5, T.z[e], d, m, 0.5, 0.1, -0.2, 0.95, "roof", "roof", mat="rw_dark")
            n += 1
    return n


def build(ways, areas, rail_meshes, roads, index, ground, rings, dsm=None, log=print, nodes=(), signs=None) -> Mesh:
    """rail_meshes: the meshes the rails were built into. rings: building outlines. dsm(x, y): surface model."""
    mesh = Mesh()
    top = RailTop(rail_meshes)
    if not top.ok:
        return mesh
    houses = _Houses(rings)
    tracks = _collect(ways, top, houses)
    if not tracks:
        return mesh
    grid = _Grid(16.0)
    for T in tracks:
        for i in np.flatnonzero(T.rail):
            grid.add(T.pts[i], (T.pts[i], T.dir[i], T.z[i], T.wire and bool(T.good[i]), T.tram))
    heavy, trams = _Grid(16.0), _Grid(16.0)
    for v in grid.d.values():
        for it in v:
            (trams if it[4] else heavy).add(it[0], it)
    n_plat = _platforms(mesh, ways, areas, grid, roads, index, ground)
    from . import stops            # (before the poles: they keep off the platforms)
    from .buildings import open_roof
    canopies = [np.asarray(o, float)[:, :2] for a in areas if "building" in a.tags and open_roof(a) for o in a.outers if len(o) >= 3]
    mid = np.array([r.mean(axis=0) for r in canopies]).reshape(-1, 2)
    solid = [r for r in rings if len(r) >= 3 and not (
        len(mid) and np.hypot(*(mid - np.asarray(r, float)[:, :2].mean(axis=0)).T).min() < 0.6)]
    kit, plates = stops.build(nodes, tracks, grid, S.SPACE, ground, _Houses(solid), log, roofs=canopies)
    mesh.extend(kit)
    if signs is not None:
        signs.extend(plates)
    sh, n_masts, n_portals = _heavy(mesh, tracks, heavy, roads, index, ground, houses, grid)
    st, n_poles, n_walls = _trams(mesh, tracks, trams, roads, index, ground, houses, dsm, grid)
    km = _wires(mesh, tracks, sh, st, roads, index) / 1000
    n_wag = _parked(mesh, tracks, grid, roads, index, ground)
    mouths = [np.asarray(w.pts[e], float) for w in ways if w.tags.get("railway") and len(w.pts) > 1
              and w.tags.get("tunnel") not in (None, "no") for e in (0, -1)]
    from .roadside import _covered
    n_buf = _buffers(mesh, tracks, grid, ground, mouths, lambda p: bool(_covered(roads, index, None, p[None], 1.0)[0]))
    log(f"Railway equipment: {km:.1f} km of overhead line, {n_masts} masts, {n_portals} portals, trams {n_poles} poles + "
        f"{n_walls} wall anchors, {n_plat} platforms, {n_wag} parked wagons, {n_buf} buffer stops")
    return mesh
