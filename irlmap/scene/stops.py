"""Tram stops. Nothing of them was built: trams had rails and wires but nowhere to get on, and mapped shelters stood
on the terrain model instead of on the street as built.

A stop is a node on a track. Beside that track, on the built surfaces, one of two things is there:
  * free ground (a footway, a square, the strip between track and house): a raised platform along the track, with
    a low kerb, a white line, ramped ends, a shelter and the stop's sign;
  * a traffic lane: people wait on the footway behind it, so shelter and sign stand there.
Every point is tested on what was really built (overhead.Space), so a stop on a bridge stands on the bridge."""

from __future__ import annotations

import numpy as np

from ..mesh import Mesh
from . import barriers as B
from . import roads as R
from . import signage as S

EDGE = 1.35              # m platform edge from the track axis
RISE = 0.28              # m platform above the rail head
FOOT = 0.10              # m the kerb leans outwards at its foot (an upright kerb throws a car)
HALF = 20.0              # m a platform reaches at most to either side of the stop
MIN_LEN = 12.0
WIDTHS = (3.2, 2.6, 2.0, 1.6)
SHELTER_W = 2.0          # m: narrower platforms get no shelter
RAMP = 2.5               # m ramp at either end
APART = 45.0             # m: stop positions of one track nearer than this are one stop
ROOF_ALONG = 35.0       # m along the track from the stop to its roof
ROOF_OFF = 3.5          # m from the axis to the near edge of a roof over a platform
LEVEL = 0.8              # m the surface may differ from the rail


def is_tram_stop(t):
    return t.get("railway") == "tram_stop" or (t.get("public_transport") == "stop_position" and t.get("tram") == "yes")


class _Ground:
    """What is underfoot at a place near height z: (height, on a carriageway)."""

    def __init__(self, space, ground, houses, grid):
        self.space, self.ground, self.houses, self.grid = space, ground, houses, grid

    def at(self, P, z):
        P, z = np.asarray(P, float).reshape(-1, 2), np.asarray(z, float).reshape(-1)
        h, road = np.full(len(P), np.nan), np.zeros(len(P), bool)
        if self.space is not None and self.space.ok:
            h, road = self.space.floor(P, z)
        for i in np.flatnonzero(np.isnan(h)):
            g = self.ground(*P[i])
            if g is not None and abs(float(g) - z[i]) < LEVEL:
                h[i] = float(g)
        return h, road

    def free(self, P, z):
        """Points where a platform or a shelter may stand, and their height."""
        h, road = self.at(P, z)
        ok = np.isfinite(h) & (np.abs(h - z) < LEVEL) & ~road
        for i in np.flatnonzero(ok):
            ok[i] = not self.houses.inside(P[i]) and not any(
                abs(q[2] - z[i]) < 1.5 and np.hypot(*(q[0] - P[i])) < 1.4 for q in self.grid.near(P[i], 1.5))
        return ok, h


def _along(T, i, half=HALF, step=1.0):
    """Axis points, directions and rail heights every `step` m around point i of a track (built parts only)."""
    a = b = i
    n = int(np.ceil(half / 2.0))
    while a > max(0, i - n) and T.rail[a - 1] and T.good[a - 1]:
        a -= 1
    while b < min(len(T.pts) - 1, i + n) and T.rail[b + 1] and T.good[b + 1]:
        b += 1
    if b - a < 3:
        return None
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(T.pts[a:b + 1], axis=0).T))]
    u = np.arange(0.0, s[-1] + 1e-6, step)
    col = lambda v: np.interp(u, s, v[a:b + 1])  # noqa: E731
    d = np.column_stack([col(T.dir[:, 0]), col(T.dir[:, 1])])
    d /= np.maximum(np.hypot(*d.T), 1e-9)[:, None]
    # (sampled rail heights step by a few cm from cell to cell: the platform is an even slab)
    z = R.smooth_1d(col(T.z), 4.0) if len(u) > 5 else col(T.z)
    return np.column_stack([col(T.pts[:, 0]), col(T.pts[:, 1])]), d, z, u - s[i - a]


def _longest(ok, u, min_len):
    best = None
    for r in R._runs(ok):
        a, b = r.start, r.stop - 1
        if u[b] - u[a] >= min_len and u[a] < 12.0 and u[b] > -12.0 and (best is None or b - a > best[1] - best[0]):
            best = (a, b)
    return best


def _fit(G, P, d, z, u, side):
    """(first, last, width, heights along the back) of the widest platform that fits beside the track, or None."""
    n = np.column_stack([-d[:, 1], d[:, 0]]) * side
    off = np.r_[EDGE + 0.1, np.arange(EDGE + 0.6, EDGE + WIDTHS[0] + 0.31, 0.5)]
    fr = np.zeros((len(P), len(off)), bool)
    hh = np.zeros_like(fr, float)
    for k, o in enumerate(off):
        fr[:, k], hh[:, k] = G.free(P + n * o, z)
    room = np.where(fr.all(axis=1), off[-1], off[np.argmin(fr, axis=1)] - 0.5) - EDGE
    for w in WIDTHS:
        r = _longest(room >= w - 0.05, u, MIN_LEN)
        if r is not None:
            k = int(np.argmin(np.abs(off - (EDGE + w))))
            return r[0], r[1], w, hh[:, k], hh[:, 0]
    return None


def _platform(mesh, P, d, z, side, w, back, front):
    """The raised slab: top, leaning kerb with its white line, back and ends, all closed."""
    n = np.column_stack([-d[:, 1], d[:, 0]]) * side
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    up = np.clip(np.minimum(s, s[-1] - s) / RAMP, 0.0, 1.0)
    f = np.nan_to_num(front, nan=0.0) + 0.02
    b = np.nan_to_num(back, nan=0.0) + 0.02
    top_f = np.maximum(f, f + (z + RISE - f) * up)
    top_b = np.maximum(b, b + (z + RISE - b) * up)
    a0, a1, a2, a3 = P + n * (EDGE - FOOT), P + n * EDGE, P + n * (EDGE + 0.25), P + n * (EDGE + w)
    lo_f, lo_b = np.minimum(z, f) - 0.25, b - 0.4
    top2 = top_f + (top_b - top_f) * (0.25 / w)

    def band(mat, p, zp, q, zq, want, tile=2.0):
        for i in range(len(p) - 1):
            L = float(np.hypot(*(q[i] - p[i])) + abs(zq[i] - zp[i]))
            S._face(mesh, mat, [(*p[i], zp[i]), (*p[i + 1], zp[i + 1]), (*q[i + 1], zq[i + 1]), (*q[i], zq[i])],
                    want(i), [(s[i] / tile, 0), (s[i + 1] / tile, 0), (s[i + 1] / tile, L / tile), (s[i] / tile, L / tile)])
    band("sw_curb", a0, lo_f, a1, top_f, lambda i: (*-n[i], 0.3))
    band("sw_curb", a1, top_f, a2, top2, lambda i: (0, 0, 1))
    band("sw_walk", a2, top2, a3, top_b, lambda i: (0, 0, 1))
    band("sw_curb", a3, lo_b, a3, top_b, lambda i: (*n[i], 0.0))
    for i, sg in ((0, -1.0), (len(P) - 1, 1.0)):
        S._face(mesh, "sw_curb", [(*a0[i], lo_f[i]), (*a3[i], lo_b[i]), (*a3[i], top_b[i]), (*a1[i], top_f[i])],
                (*(d[i] * sg), 0.0), [(0, 0), (w / 2, 0), (w / 2, 0.2), (0, 0.2)])
    m = np.flatnonzero(up >= 1.0)
    for i, j in zip(m, m[1:]):
        q = [(*(P[k] + n[k] * (EDGE + o)), top_f[k] + (top_b[k] - top_f[k]) * o / w + 0.012)
             for k, o in ((i, 0.42), (j, 0.42), (j, 0.54), (i, 0.54))]
        S._face(mesh, "rs_paint", q, (0, 0, 1), [(0, 0), (1, 0), (1, 1), (0, 1)])
    return top_f, top_b


def _sign(mesh, signs, p, facing, z):
    S._claim(p)
    S._pole(mesh, p, z - 0.3, z + 2.95)
    for f in (facing, -facing):
        S._shaped_plate(signs, "rs_sign", p, z + 2.35, f, 0.55, S.SIGN_CELLS["tram"], S.sign_shape("tram"))


def _kerb_stop(mesh, signs, G, P, d, z, u, side):
    """Shelter and sign on the footway behind the lanes beside the track. 0: no room, 1: sign, 2: with shelter."""
    n = np.column_stack([-d[:, 1], d[:, 0]]) * side
    place = None
    for k in sorted(range(0, len(P), 3), key=lambda k: abs(u[k])):
        # the first place off the carriageway, seen from the track
        off = np.arange(EDGE + 0.4, 11.0, 0.5)
        _, road = G.at(P[k] + n[k] * off[:, None], np.full(len(off), z[k]))
        if not road.any():
            continue
        o = off[np.flatnonzero(road)[-1]] + 0.9
        c = P[k] + n[k] * o
        ok, h = G.free(c[None], z[k:k + 1])
        if not ok[0] or not S._free(c):
            continue
        q = np.array([c + d[k] * a + n[k] * b for a in (-2.1, 0.0, 2.1) for b in (0.2, 1.0, 1.9)])
        ok, hq = G.free(q, np.full(len(q), z[k]))
        if ok.all() and np.ptp(hq) < 0.35:
            _sign(mesh, signs, c + d[k] * 2.9, d[k], float(h[0]))
            B.hut(mesh, c + n[k] * 0.2, d[k], n[k], float(hq.min()), float(hq.max()), depth=1.4)
            S._claim(c + n[k] * 0.9)
            return 2
        place = place or (c, d[k], float(h[0]))
    if place is None:
        return 0
    _sign(mesh, signs, *place)
    return 1


def _under_roof(T, i, roofs):
    """The surveyed roof of this stop: (track point beside its middle, side), or None. Where it stands is where people
    wait: a platform laid out from the stop's node alone ended up beside its own roof."""
    best = None
    n = np.array([-T.dir[i][1], T.dir[i][0]])
    for r in roofs:
        c = r.mean(axis=0)
        k = int(np.argmin(np.hypot(*(T.pts - c).T)))
        if np.hypot(*(T.pts[k] - T.pts[i])) > ROOF_ALONG or not (T.rail[k] and T.good[k]):
            continue
        n = np.array([-T.dir[k][1], T.dir[k][0]])
        off = (r - T.pts[k]) @ n
        sg = 1.0 if off.mean() > 0 else -1.0
        near = float((off * sg).min())
        if not 0.3 < near < ROOF_OFF or np.ptp((r - T.pts[k]) @ T.dir[k]) < 3.0:
            continue
        if best is None or near < best[0]:
            best = (near, k, sg)
    return None if best is None else best[1:]


def build(nodes, tracks, grid, space, ground, houses, log=print, roofs=()):
    """(mesh, signs) of all tram stops. tracks, grid: railinfra's built tracks. roofs: outlines of open roofs."""
    roofs = [np.asarray(r, float)[:, :2] for r in roofs if len(r) >= 3]
    mesh, signs = Mesh(), Mesh()
    G = _Ground(space, ground, houses, grid)
    trams = [T for T in tracks if T.tram]
    done, count = [], {"platform": 0, "footway": 0, "sign": 0, "none": 0}
    lost = []
    for _, tags, p in nodes or []:
        if not is_tram_stop(tags) or not trams:
            continue
        p = np.asarray(p, float)
        best = None
        for T in trams:
            e = np.hypot(*(T.pts - p).T)
            e[~(T.rail & T.good)] = np.inf
            i = int(np.argmin(e))
            if e[i] < 6.0 and (best is None or e[i] < best[0]):
                best = (e[i], T, i)
        if best is None:
            continue
        # one node may stand between two tracks: each of them is served
        _, T, i = best
        for T, i in [(T, i)] + [(o, int(np.argmin(np.hypot(*(o.pts - T.pts[i]).T)))) for o in trams if o is not T]:
            if best[1] is not T:
                q = T.pts[i]
                if not (T.rail[i] and T.good[i]) or np.hypot(*(q - best[1].pts[best[2]])) > 6.0 \
                        or abs(T.dir[i] @ best[1].dir[best[2]]) < 0.95 or abs(T.z[i] - best[1].z[best[2]]) > 1.0:
                    continue
            c, dd = T.pts[i], T.dir[i]
            if any(np.hypot(*(c - q)) < APART and abs((c - q) @ np.array([-e[1], e[0]])) < 1.5 for q, e in done):
                continue
            roof = _under_roof(T, i, roofs)
            line = _along(T, i if roof is None else roof[0])
            if line is None:
                continue
            P, d, z, u = line
            n = np.array([-dd[1], dd[0]])
            other = [sg for sg in (1.0, -1.0) if any(
                abs(q[2] - T.z[i]) < 1.0 and 1.8 < (q[0] - c) @ n * sg < 5.5 and abs((q[0] - c) @ dd) < 1.5
                for q in grid.near(c, 7.0))]
            sides = [sg for sg in (-1.0, 1.0) if sg not in other] or [-1.0, 1.0]
            done.append((c, dd))
            fits = [(f, roof[1]) for f in [roof and _fit(G, P, d, z, u, roof[1])] if f]
            if not fits:                                     # (no room under its roof: beside the stop itself)
                if roof is not None:
                    roof, line = None, _along(T, i)
                    if line is None:
                        continue
                    P, d, z, u = line
                fits = [(f, sg) for sg in sides if (f := _fit(G, P, d, z, u, sg)) is not None]
            if fits:
                f, sg = max(fits, key=lambda q: (q[0][2] * min(q[0][1] - q[0][0], 30), -q[1]))
                a, b, w, back, front = f
                sl = slice(a, b + 1)
                tf, tb = _platform(mesh, P[sl], d[sl], z[sl], sg, w, back[sl], front[sl])
                nn = np.column_stack([-d[sl, 1], d[sl, 0]]) * sg
                for k in range(0, b - a + 1, 2):          # (no mast on the platform's edge)
                    S._claim(P[sl][k] + nn[k] * (EDGE + min(w * 0.5, 1.4)))
                m = (b - a) // 2
                zt = float(tb[m])
                if w >= SHELTER_W and roof is None:
                    B.hut(mesh, P[sl][m] + nn[m] * (EDGE + w - 1.35), d[sl][m], nn[m], zt - 0.05, zt, depth=1.25)
                k = min(m + 4, b - a - 3)
                _sign(mesh, signs, P[sl][k] + nn[k] * (EDGE + w - 0.3), d[sl][k], float(tb[k]))
                count["platform"] += 1
                continue
            got = 0
            for sg in sides:
                got = _kerb_stop(mesh, signs, G, P, d, z, u, sg)
                if got:
                    break
            count[("none", "sign", "footway")[got]] += 1
            if not got:
                lost.append(tuple(np.round(c).astype(int).tolist()))
    if any(count.values()):
        log(f"Tram stops: {count['platform']} platforms, {count['footway']} with a shelter on the footway, "
            f"{count['sign']} with a sign only, {count['none']} without room {lost[:8] if lost else ''}")
    return mesh, signs
