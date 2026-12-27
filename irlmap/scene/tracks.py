"""All rail and tram tracks as ONE network: what kind of bed a track has, and how high it lies.

Every OSM piece used to get its height on its own: a viaduct ended 5 m above the track it continues, two
pieces of one viaduct lay 1.5 m apart, tram rails jumped straight up from a square to the bridge over it, and
every asphalt patch pulled the rails down. Here all pieces that share a point share its height; bridges take
the height of the road deck under them or of the surface model, the ground tracks their ground, and
between them the line climbs no steeper than trains do.

Bed (`classify`): the cadastral survey knows railway land. Main-line and yard tracks on it lie in ballast;
old sidings running in a street have their rails in the asphalt, like a tram."""

from __future__ import annotations

import copy
import heapq
import warnings

import numpy as np

from . import roads as R

KNOT = 4.0               # m between the unknown heights
GRADE = {"tram": 0.07}   # steepest ramp from a bridge down to the ground; everything else:
GRADE_RAIL = 0.035
STEEPEST = {"tram": 0.11}  # no track rises more than this anywhere
STEEPEST_RAIL = 0.07
WAVE = {"tram": 45.0}    # m: shortest height wave
WAVE_RAIL = 90.0
RAIL_ABOVE = 0.38        # m rail head over the ground on open ballast (bed + sleeper + rail)
STREET = "irl:street"    # tag of a heavy track whose rails lie in a street
STREET_MIN = 45.0        # m
SPREAD = 15.0            # m over which a bed kind is evened out along the track
BESIDE = 6.5             # m: tracks on bridges this close have one height
PAVED = ("Strasse_Weg", "uebrige_befestigte", "Trottoir", "Verkehrsinsel")
GROUND_KINDS = ("rail", "light_rail", "narrow_gauge", "tram")


def usable(w) -> bool:
    t = w.tags
    return t.get("railway") in GROUND_KINDS and len(w.pts) > 1 and t.get("tunnel") in (None, "no") \
        and t.get("covered") != "yes"


def on_bridge(w) -> bool:
    return w.tags.get("bridge") not in (None, "no")


def is_tram(w) -> bool:
    return w.tags.get("railway") == "tram"


def in_street(w) -> bool:
    """Rails in the road surface: trams, and sidings that run in a street."""
    return is_tram(w) or STREET in w.tags


def gauge_of(w) -> float:
    g = w.tags.get("gauge", "")
    if g.isdigit():
        return int(g) / 1000.0
    return 1.0 if w.tags.get("railway") in ("tram", "narrow_gauge") else 1.435


def solve(n, rows, x0=None, iters=600, tol=1e-5):
    """Least squares over rows [(index (m, k), coefficients (m, k) or (k,), target (m,), weight (m,))] by
    conjugate gradients (no scipy here)."""
    I, J, C, B = [], [], [], []
    m = 0
    for idx, co, tgt, w in rows:
        idx = np.asarray(idx, int)
        if not len(idx):
            continue
        idx = idx.reshape(len(idx), -1)
        co = np.broadcast_to(np.asarray(co, float), idx.shape)
        sw = np.sqrt(np.broadcast_to(np.asarray(w, float), (len(idx),)))
        I.append(np.repeat(np.arange(m, m + len(idx)), idx.shape[1]))
        J.append(idx.ravel())
        C.append((co * sw[:, None]).ravel())
        B.append(np.broadcast_to(np.asarray(tgt, float), (len(idx),)) * sw)
        m += len(idx)
    I, J, C, B = (np.concatenate(v) for v in (I, J, C, B))
    A = lambda x: np.bincount(I, C * x[J], m)
    At = lambda y: np.bincount(J, C * y[I], n)
    diag = np.bincount(J, C * C, n) + 1e-9
    x = np.zeros(n) if x0 is None else np.asarray(x0, float).copy()
    r = At(B - A(x)) - 1e-9 * x
    z = r / diag
    p, rz = z.copy(), float(r @ z)
    stop = tol * max(np.sqrt(abs(rz)), 1e-9)
    for _ in range(iters):
        if np.sqrt(abs(rz)) < stop or rz == 0:
            break
        q = At(A(p)) + 1e-9 * p
        a = rz / float(p @ q)
        x += a * p
        r -= a * q
        z = r / diag
        rz, old = float(r @ z), rz
        p = z + rz / old * p
    return x


class Graph:
    """Knots every KNOT m along the ways; ends that share an OSM point share their knot."""

    def __init__(self, ways):
        self.ways = ways
        self.pts, self.s, self.ids = [], [], []
        node, P, owner = {}, [], []
        for k, w in enumerate(ways):
            q = R.resample(np.asarray(w.pts, float), KNOT)
            ids = np.empty(len(q), int)
            for i, p in enumerate(q):
                key = tuple(np.round(p, 1)) if i in (0, len(q) - 1) else None
                if key is not None and key in node:
                    ids[i] = node[key]
                    continue
                ids[i] = len(P)
                if key is not None:
                    node[key] = ids[i]
                P.append(p)
                owner.append(k)
            self.pts.append(q)
            self.s.append(np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
            self.ids.append(ids)
        self.P = np.array(P).reshape(-1, 2)
        self.owner = np.array(owner, int)
        self.n = len(P)
        self.edges = np.concatenate([np.column_stack([i[:-1], i[1:]]) for i in self.ids]) if ways else np.zeros((0, 2), int)
        self.len = np.concatenate([np.diff(s) for s in self.s]) if ways else np.zeros(0)
        self._joints()

    def _joints(self):
        """bends: knot triples running on (inside a way and through its joints). tees: ends that lie on the middle
        of another way (a switch): (end knot, knot a, knot b, share of b)."""
        bends = [np.column_stack([i[:-2], i[1:-1], i[2:]]) for i in self.ids if len(i) > 2]
        ends = {}
        for k, i in enumerate(self.ids):
            for e, nxt in ((i[0], i[1]), (i[-1], i[-2])):
                ends.setdefault(int(e), []).append((k, int(nxt)))
        extra = []
        for e, out in ends.items():
            for a in range(len(out)):
                for b in range(a + 1, len(out)):
                    u, v = self.P[out[a][1]] - self.P[e], self.P[out[b][1]] - self.P[e]
                    if u @ v < -0.9 * np.linalg.norm(u) * np.linalg.norm(v):
                        extra.append((out[a][1], e, out[b][1]))
        if extra:
            bends.append(np.array(extra))
        self.bends = np.concatenate(bends) if bends else np.zeros((0, 3), int)
        verts = {}
        for k, w in enumerate(self.ways):
            for p in np.asarray(w.pts, float)[1:-1]:
                verts.setdefault(tuple(np.round(p, 1)), []).append(k)
        tees = []
        for e, out in ends.items():
            for k in verts.get(tuple(np.round(self.P[e], 1)), ()):
                if any(k == o for o, _ in out):
                    continue
                q = self.pts[k]
                t, dist, _ = R._project_many(self.P[e][None], q[:-1], q[1:])
                j = int(dist[0].argmin())
                tees.append((e, self.ids[k][j], self.ids[k][j + 1], float(np.clip(t[0, j], 0, 1))))
        self.tees = tees

    def tee_rows(self, w):
        if not self.tees:
            return []
        t = np.array(self.tees)
        return [(t[:, :3].astype(int), np.column_stack([-np.ones(len(t)), 1 - t[:, 3], t[:, 3]]), 0.0, w)]


def classify(ways, polys, over=None, log=print):
    """Heavy tracks split where they change between ballast (railway land) and rails in the street (surveyed
    street / hard surface): the street pieces get the tag STREET. polys: land cover of the survey
    {kind: [(outer, holes)]}; over(points) -> bool: under a road bridge, where the survey shows the bridge."""
    ways = list(ways)
    heavy = [k for k, w in enumerate(ways) if usable(w) and not is_tram(w)]
    if not heavy or not polys:
        return ways
    g = Graph([ways[k] for k in heavy])
    rail = R._AreaMask(polys.get("Bahn", [])).inside(g.P)
    paved = np.zeros(g.n, bool)
    for kind in PAVED:
        if polys.get(kind):
            paved |= R._AreaMask(polys[kind]).inside(g.P)
    known = rail | paved
    if over is not None:
        known &= ~over(g.P)
    for w, ids in zip(g.ways, g.ids):
        if on_bridge(w):
            known[ids] = False
    val = np.where(rail, 0.0, 1.0)
    ks = np.flatnonzero(known)
    if not len(ks):
        return ways
    x = solve(g.n, [(ks[:, None], 1.0, val[ks], 1.0), (np.arange(g.n)[:, None], 1.0, 0.0, 1e-4),
                    (g.edges, (1.0, -1.0), 0.0, (SPREAD / KNOT) ** 2)] + g.tee_rows((SPREAD / KNOT) ** 2))
    street = x > 0.5
    _drop_short(g, street)
    out, m = [w for k, w in enumerate(ways) if k not in set(heavy)], 0.0
    for w, q, s, ids in zip(g.ways, g.pts, g.s, g.ids):
        f = street[ids]
        if on_bridge(w) or not f.any():
            out.append(w)
            continue
        raw = np.asarray(w.pts, float)
        sr = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(raw, axis=0), axis=1))]
        cut = [0.0] + [float((s[i] + s[i + 1]) / 2 * sr[-1] / s[-1]) for i in np.flatnonzero(f[:-1] != f[1:])] + [float(sr[-1])]
        at = lambda v: np.array([np.interp(v, sr, raw[:, 0]), np.interp(v, sr, raw[:, 1])])
        for a, b in zip(cut[:-1], cut[1:]):
            piece = copy.copy(w)
            piece.tags = dict(w.tags)
            mid = raw[(sr > a + 0.05) & (sr < b - 0.05)]
            piece.pts = np.vstack([at(a)[None], mid, at(b)[None]])
            if f[int(np.clip(np.searchsorted(s, (a + b) / 2 * s[-1] / sr[-1]), 0, len(f) - 1))]:
                piece.tags[STREET] = "yes"
                m += b - a
            out.append(piece)
    if m:
        log(f"Railways: {m / 1000:.1f} km of sidings run in streets (rails in the asphalt, no ballast)")
    return out


def _drop_short(g, street):
    """A street that only crosses the tracks (over a bridge or on the level) is no track in a street: pieces shorter
    than STREET_MIN between two stretches of ballast. (Under a road bridge they paved the cutting.)"""
    nb = [[] for _ in range(g.n)]
    for (a, b), ln in zip(g.edges, g.len):
        nb[a].append((int(b), ln))
        nb[b].append((int(a), ln))
    seen = np.zeros(g.n, bool)
    for k0 in np.flatnonzero(street):
        if seen[k0]:
            continue
        part, todo, rail, length = [], [int(k0)], set(), 0.0
        seen[k0] = True
        while todo:
            k = todo.pop()
            part.append(k)
            for m, ln in nb[k]:
                if not street[m]:
                    rail.add(m)
                    continue
                length += ln / 2
                if not seen[m]:
                    seen[m] = True
                    todo.append(m)
        if len(rail) > 1 and length < STREET_MIN:
            street[part] = False


class Surfaces:
    """Finished drivable surfaces (road ribbons, paving): the height closest to `near`."""

    def __init__(self, *parts):
        self.parts = [p for p in parts if p is not None]

    def height(self, pts, near):
        z = np.full(len(pts), np.nan)
        for s in self.parts:
            q = s.height(pts, near=near)
            better = np.isfinite(q) & (np.isnan(z) | (np.abs(q - near) < np.abs(z - near)))
            z = np.where(better, q, z)
        return z


def _left(pts):
    d = np.gradient(pts, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    return np.column_stack([-d[:, 1], d[:, 0]])


SIDE = (1.4, 2.0, 2.6, 3.2, 4.5, 6.0, 7.0)     # m beside a tram on a bridge: carriageways whose deck it shares
MOUTH = 35.0             # m before a tunnel in which the ground may be the bank over its portal
SKIP = 0.5               # cost of a point on a bridge without a height
NO_END = 6.0             # cost of a bridge that does not come near the ground where its approach begins
BANK = 14.0              # m behind the end of a bridge
HOLLOW = 45.0            # m on both sides of a bridge's end where the track may not dive into the hollow under the bridge
SAG = 0.02               # (its slope down into a real dip there)
LOOK = 12                # points without a height in a row
CLEAR_OF_GROUND = 1.5    # m the surface model / a road deck must stand above the ground to be the bridge


class Network:
    """Heights of all tracks. ground(x, y) -> height or None; surf: Surfaces; deck(x, y): surface model.
    lines: one per way (with ground under it): .way .pts .s .H (rail head) .g (ground), `at(line, s)`."""

    def __init__(self, ways, ground, surf=None, deck=None):
        holes = {tuple(np.round(np.asarray(w.pts[e], float), 1)) for w in ways if w.tags.get("railway") in GROUND_KINDS
                 and w.tags.get("tunnel") not in (None, "no") and len(w.pts) > 1 for e in (0, -1)}
        ways = self._inside([w for w in ways if usable(w)], ground)
        self.g = g = Graph(ways)
        n = g.n
        self.H = np.zeros(n)
        if not n:
            self.zg = np.zeros(0)
            return
        self.zg = zg = np.array([_num(ground(*p)) for p in g.P])
        bad = ~np.isfinite(zg)
        if bad.any():
            zg[bad] = np.nanmean(zg)
        tram = np.array([is_tram(ways[k]) for k in g.owner])
        street = np.array([in_street(ways[k]) for k in g.owner])
        bridge = np.zeros(n, bool)
        inner = np.zeros(n, bool)           # (a knot shared by a bridge and its approach counts as bridge)
        left = np.zeros((n, 2))
        for w, q, ids in zip(ways, g.pts, g.ids):
            left[ids] = _left(q)
            if on_bridge(w):
                bridge[ids] = True
                inner[ids[1:-1]] = True
        d = zg + np.where(street, 0.0, RAIL_ABOVE)
        w = np.where(bridge, 0.0, 1.0)
        surf = surf if surf is not None else Surfaces()
        on = surf.height(g.P, zg)
        flat = np.isfinite(on) & (np.abs(on - zg) < 0.8) & ~bridge
        d[flat], w[flat] = on[flat], 5.0
        b = np.flatnonzero(bridge)
        hollow = np.zeros(n, bool)
        if len(b):
            free = np.zeros(n, bool)            # knots where a bridge ends and its approach begins
            for wy, ids in zip(ways, g.ids):
                if not on_bridge(wy):
                    free[ids] = True
            zb, wb = self._bridge_heights(g.P[b], left[b], zg[b], tram[b], surf, deck)
            zb, wb = self._one_line(b, zb, wb, free, surf, deck)
            zb = np.where(street[b], zb, np.where(wb > 2, zb, zb + 0.1))
            d[b], w[b] = zb, wb
            hollow = self._hollows(d, w, bridge, np.flatnonzero(free & bridge))
        dark = self._mouths(d, w, holes)
        w[hollow] = 0.0
        self._ramps(d, w, bridge, tram)
        w[hollow] = 0.0
        lam = np.where(tram[g.bends[:, 1]], (WAVE["tram"] / KNOT / 6.283) ** 4, (WAVE_RAIL / KNOT / 6.283) ** 4) \
            if len(g.bends) else np.zeros(0)
        base = [(g.bends, (1.0, -2.0, 1.0), 0.0, lam), (g.edges, (1.0, -1.0), 0.0, 1e-3)] + g.tee_rows(60.0) \
            + self._beside(bridge | (d > zg + 1.5), left, tram)
        one = np.arange(n)[:, None]
        for turn in range(3):
            H = solve(n, base + [(one, 1.0, np.where(w > 0, d, 0.0), w)], x0=np.where(w > 0, d, zg))
            if turn == 2:
                break
            # holes and trains in the surface model: outliers against the line itself drop out
            out = bridge & (w > 0) & (w < 2) & (np.abs(d - H) > (1.0 if turn else 1.8))
            w[out] = 0.0
            # a ramp road beside or under a raised track carries it
            up = (H > zg + 1.0) & ~flat & ~hollow
            if up.any():
                z = surf.height(g.P[up], H[up])
                # (raised itself: a quay a metre under a tram bridge pulled the bridge down onto the bank)
                ok = np.isfinite(z) & (np.abs(z - H[up]) < 1.2) & ((z > zg[up] + 0.6) | (np.abs(z - H[up]) < 0.4))
                d[np.flatnonzero(up)[ok]], w[np.flatnonzero(up)[ok]] = z[ok], 5.0
        self.H = self._no_humps(np.where(dark, H, np.maximum(H, zg - 0.3)), tram)
        self.bridge = bridge

    def _hollows(self, d, w, bridge, ends):
        """Knots around the end of a bridge (ends) that lie in a hollow: higher ones on both sides. A bridge mapped too
        short took the ground at its foot for its last points: the track dived off it and climbed up again."""
        g = self.g
        out = np.zeros(g.n, bool)
        nb = [[] for _ in range(g.n)]
        for (a, b), ln in zip(g.edges, g.len):
            nb[a].append((int(b), ln))
            nb[b].append((int(a), ln))
        for e in ends:
            far = {e: 0.0}                          # distance along the track, minus on the bridge
            for sign in (-1.0, 1.0):
                todo = [(m, ln) for m, ln in nb[e] if bridge[m] == (sign < 0)]
                while todo:
                    m, s = todo.pop()
                    if s > HOLLOW or abs(far.get(m, 1e9)) <= s:
                        continue
                    far[m] = sign * s
                    todo += [(j, s + ln) for j, ln in nb[m] if j != e]
            k = np.array([j for j in far if w[j] > 0], int)
            if len(k) < 3:
                continue
            t = np.array([far[j] for j in k])
            gap = t[None] - t[:, None]
            low = d[k][None] - SAG * np.abs(gap)
            need = np.minimum(np.where(gap > 0, low, -np.inf).max(axis=1), np.where(gap < 0, low, -np.inf).max(axis=1))
            out[k[need - d[k] > 0.6]] = True
        return out

    def _mouths(self, d, w, holes):
        """Tracks before a tunnel run on into the bank: they climbed the slope over the portal. True where the ground
        stands too high for them (its height does not count there)."""
        g = self.g
        out = np.zeros(g.n, bool)
        start = [k for k in range(g.n) if tuple(np.round(g.P[k], 1)) in holes] if holes else []
        if not start:
            return out
        nb = [[] for _ in range(g.n)]
        for (a, b), ln in zip(g.edges, g.len):
            nb[a].append((int(b), ln))
            nb[b].append((int(a), ln))
        for k0 in start:
            far, heap = {k0: 0.0}, [(0.0, k0)]
            while heap:
                s, k = heapq.heappop(heap)
                for m, ln in nb[k]:
                    if s + ln < far.get(m, MOUTH + 15.0):
                        far[m] = s + ln
                        heapq.heappush(heap, (s + ln, m))
            ref = [d[k] for k, s in far.items() if s >= MOUTH]
            ref = float(np.median(ref)) if ref else min(d[k] for k in far)
            for k, s in far.items():
                if s < MOUTH and d[k] > ref + 0.5 + 0.045 * (MOUTH - s):
                    out[k] = True
        w[out] = 0.0
        return out

    def _no_humps(self, H, tram):
        """No track is steeper than STEEPEST anywhere: humps (wrong heights in the surface model) are cut down to it."""
        g = self.g
        H = np.array(H, float)
        a, b = g.edges.T
        rise = g.len * np.where(tram[a] & tram[b], STEEPEST["tram"], STEEPEST_RAIL)
        for _ in range(400):
            new = H.copy()
            np.minimum.at(new, a, H[b] + rise)
            np.minimum.at(new, b, H[a] + rise)
            if np.abs(new - H).max(initial=0.0) < 1e-3:
                break
            H = new
        return H

    @staticmethod
    def _inside(ways, ground):
        """Ways cut to the map (tracks once ran on up to 1.8 km beyond its edge in the air)."""
        out = []
        for w in ways:
            q = R.resample(np.asarray(w.pts, float), 2.0)
            ok = np.array([np.isfinite(_num(ground(*p))) for p in q])
            if ok.all():
                out.append(w)
                continue
            for r in R._runs(ok):
                if r.stop - r.start >= 3:
                    p = copy.copy(w)
                    p.pts = q[r]
                    out.append(p)
        return out

    @staticmethod
    def _bridge_heights(P, left, zg, tram, surf, deck):
        """(height, weight) of tracks on bridges: the road deck under (or for trams right beside) them,
        else the surface model where it is flat across, else unknown (weight 0)."""
        top = surf.height(P, zg + 1e4)
        t = np.flatnonzero(tram)
        for off in SIDE if len(t) else ():
            for sg in (-1.0, 1.0):
                q = surf.height(P[t] + left[t] * sg * off, zg[t] + 1e4)
                top[t] = np.fmax(top[t], np.where(q > zg[t] + CLEAR_OF_GROUND, q, np.nan))
        top = np.where(top > zg + CLEAR_OF_GROUND, top, np.nan)
        sm = np.full(len(P), np.nan)
        if deck is not None:
            q = np.stack([P + left * o for o in (-1.0, 0.0, 1.0)], axis=1)
            v = np.array([[_num(deck(float(x), float(y))) for x, y in r] for r in q])
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mid, span = np.nanmedian(v, axis=1), np.nanmax(v, axis=1) - np.nanmin(v, axis=1)
            sm = np.where((span < 0.6) & (mid > zg + CLEAR_OF_GROUND) & (mid < zg + 45), mid, np.nan)
        # (a street passing under the bridge is no deck: the bridge stands well above it)
        # (but what stands over a road deck beside a tram is a tree, a shelter or a wire, never the tram: the line once
        #  climbed 11 m over the bridge it runs on, like a gateway)
        road = np.isfinite(top) & ~(np.isfinite(sm) & (np.abs(sm - top) > 2.0) & ~(tram & (sm > top)))
        z = np.where(road, top, np.where(np.isfinite(sm), sm, zg))
        return z, np.where(road, 5.0, np.where(np.isfinite(sm), 1.0, 0.0))

    def _one_line(self, b, zb, wb, free, surf, deck):
        """The heights along a bridge that belong together. Where a tram ramp ends UNDER a road bridge the height above
        a point is the other bridge: the line jumped 6 m up there and pulled the street behind it along (user
        feedback). Every point may take the height found for it, the surface model or the ground (or none); the
        cheapest way through without steps steeper than a track wins."""
        g = self.g
        pos = np.full(g.n, -1)
        pos[b] = np.arange(len(b))
        zb, wb = zb.copy(), wb.copy()
        done = np.zeros(len(b), bool)
        # (the ground right at a bridge's end may be the street below it: the approach a little further out counts)
        bank = np.full(g.n, -np.inf)
        for way, ids, s in zip(g.ways, g.ids, g.s):
            if not on_bridge(way):
                for e, near in ((ids[0], s < BANK), (ids[-1], s > s[-1] - BANK)):
                    bank[e] = max(bank[e], float(self.zg[ids][near].max()))
        for way, ids, s in zip(g.ways, g.ids, g.s):
            if not on_bridge(way):
                continue
            k = pos[ids]
            z0, zg = zb[k], self.zg[ids]
            sm = np.array([_num(deck(float(x), float(y))) for x, y in g.P[ids]]) if deck is not None else np.full(len(k), np.nan)
            low = surf.height(g.P[ids], zg)
            # (a lower bridge under this one: trams often run between its carriageways, not on them)
            under = np.full(len(k), np.nan)
            left = _left(g.P[ids])
            for off in (0.0, *SIDE):
                for sg in (-1.0, 1.0):
                    q = surf.height(g.P[ids] + left * sg * off, zg)
                    under = np.where(np.isfinite(under), under, np.where((q > zg + 1.0) & ~(q > z0 - 2.5), q, np.nan))
            C = np.column_stack([np.where(wb[k] > 0, z0, np.nan), sm, np.where(np.abs(low - zg) < 2.5, low, zg), under])
            end = np.zeros(len(k), bool)
            end[[0, -1]] = free[ids[[0, -1]]]
            C[end, 2] = np.maximum(C[end, 2], bank[ids[end]])
            U = np.column_stack([np.zeros(len(k)), np.full(len(k), 0.3), np.where(end, 0.0, 0.8), np.full(len(k), 0.1)])
            # (its approach is no bridge: where one ends, it is near the ground, not on the bridge above)
            U[end] += 3.0 * np.maximum(np.abs(C[end] - C[end][:, 2:3]) - 2.0, 0.0)
            U[~np.isfinite(C)] = np.inf
            steep = STEEPEST["tram"] if is_tram(way) else STEEPEST_RAIL
            at = np.arange(len(k))
            cost = U + (at * SKIP + (at > 0) * end[0] * NO_END)[:, None]
            back = np.full((len(k), 4, 2), -1)
            for i in range(1, len(k)):
                for j in range(max(0, i - LOOK), i):
                    over = np.maximum(np.abs(C[i][:, None] - C[j][None]) - steep * (s[i] - s[j]) - 0.15, 0.0)
                    v = cost[j][None] + np.where(np.isfinite(over), 3.0 * over, np.inf) + (i - j - 1) * SKIP + U[i][:, None]
                    m = v.argmin(axis=1)
                    v = v[np.arange(4), m]
                    better = v < cost[i]
                    cost[i][better] = v[better]
                    back[i][better] = np.column_stack([np.full(4, j), m])[better]
            last = cost + ((len(k) - 1 - at) * SKIP + (at < len(k) - 1) * end[-1] * NO_END)[:, None]
            if not np.isfinite(last).any():
                continue
            i, c = np.unravel_index(int(np.argmin(last)), last.shape)
            pick = np.full(len(k), -1)
            while i >= 0:
                pick[i] = c
                i, c = back[i, c]
            for i, c in enumerate(pick):
                if done[k[i]]:
                    continue
                done[k[i]] = True
                if c < 0 or (c == 1 and np.isfinite(C[i, 0]) and abs(C[i, 0] - C[i, 1]) < 0.5):
                    wb[k[i]] = 0.0 if c < 0 else wb[k[i]]
                elif c:
                    zb[k[i]], wb[k[i]] = C[i, c], (1.0 if c == 1 else 5.0)
        return zb, wb

    def _ramps(self, d, w, bridge, tram):
        """Ground tracks behind a bridge come down from its height no steeper than GRADE."""
        g = self.g
        nb = [[] for _ in range(g.n)]
        for (a, b), ln in zip(g.edges, g.len):
            nb[a].append((int(b), ln))
            nb[b].append((int(a), ln))
        for e, a, b, _ in g.tees:
            nb[e] += [(int(a), 0.5), (int(b), 0.5)]
            nb[a].append((e, 0.5))
            nb[b].append((e, 0.5))
        best = np.full(g.n, -np.inf)
        heap = []
        # (from the last known height of a bridge: its very end often shows the bank in the surface model)
        for k in np.flatnonzero(bridge & (w > 0)):
            best[k] = d[k]
            heap.append((-d[k], int(k)))
        heapq.heapify(heap)
        while heap:
            z, k = heapq.heappop(heap)
            z = -z
            if z < best[k] - 1e-9:
                continue
            for m, ln in nb[k]:
                v = z - ln * (GRADE["tram"] if tram[k] else GRADE_RAIL)
                if v > best[m] + 1e-6 and v > self.zg[m] + 0.2 and not (bridge[m] and w[m] > 0):
                    best[m] = v
                    heapq.heappush(heap, (-v, m))
        up = ~bridge & (best > d + 0.05)
        d[up], w[up] = best[up], 1.0

    def _beside(self, high, left, tram):
        """Rows: raised tracks side by side have one height."""
        g = self.g
        k = np.flatnonzero(high)
        cells = {}
        for i in k:
            cells.setdefault(tuple(np.floor(g.P[i] / 8.0).astype(int)), []).append(i)
        rows = []
        for i in k:
            c = np.floor(g.P[i] / 8.0).astype(int)
            js = [j for a in (-1, 0, 1) for b in (-1, 0, 1) for j in cells.get((c[0] + a, c[1] + b), ())
                  if g.owner[j] != g.owner[i] and tram[j] == tram[i]]
            if not js:
                continue
            rel = g.P[js] - g.P[i]
            lat = np.abs(rel @ left[i])
            along = np.abs(rel[:, 0] * left[i][1] - rel[:, 1] * left[i][0])
            ok = (lat < BESIDE) & (along < KNOT * 0.6) & (lat > 0.3)
            if ok.any():
                rows.append((i, js[int(np.argmin(np.where(ok, lat, 99.0)))]))
        return [(np.array(rows), (1.0, -1.0), 0.0, 4.0)] if rows else []

    def __iter__(self):
        """(way, points, distance, rail head height, ground height, tag bridge per point) of every way."""
        g = self.g
        for w, q, s, ids in zip(g.ways, g.pts, g.s, g.ids):
            yield w, q, s, self.H[ids], self.zg[ids]

    def fine(self, q, s, H, step):
        """A line at `step` m: (points, heights)."""
        p = R.resample(q, step)
        sp = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        return p, np.interp(sp * s[-1] / max(sp[-1], 1e-9), s, H)


def _num(v) -> float:
    return np.nan if v is None else float(np.asarray(v).reshape(-1)[0])
