"""Bridge structures: decks, parapets, piers, abutments and stone arches (round B).

Road bridges are built per deck RUN (the bridge pieces of one street end to end), so a viaduct split
into many short OSM ways still gets its piers at a regular spacing. Rules:
- a pier never stands in a carriageway below it (any road, other decks included) or on a railway or
  tram track; it moves along the deck to the next free place, else the span gets longer;
- decks that touch or merge (ramps, one-way pairs side by side) are one surface (roads.deck_groups,
  ribbons laid onto each other); only the most important deck draws its underside where they overlap,
  and parapets stand only where no other drivable surface continues at about the deck's level;
- every deck end that stands above the ground gets an abutment;
- the deck is DECK thick over roads (the headroom rule counts with that), elsewhere it is as deep as
  its span asks for (DEPTH_PER_SPAN, DEPTH_MAX);
- old masonry bridges (Road.structure "stone") over water or open ground get stone arches between
  thick piers instead of a flat slab.
"""

from __future__ import annotations

import numpy as np

from ..mesh import Mesh
from . import guardrails
from . import roads as R

SPAN = 24.0            # pier spacing (m) of an ordinary deck
SPAN_LONG = 34.0       # ... of a long deck high over a river or a valley
SPAN_ARCH = 24.0       # arch span of a stone bridge
LONG_LEN, LONG_H = 80.0, 6.0     # a deck run this long and this high (median) is a long bridge
PIER_MIN_H = 2.5       # deck underside this far above the ground: a pier stands there
PIER_ALONG = 1.2       # pier thickness along the deck
PIER_SHIFT = 0.45      # a blocked pier moves along the deck by up to this share of the span
PIER_CLEAR = 0.8       # m kept free between a pier and a carriageway below
RAIL_CLEAR = 2.6       # m between a pier and the centre line of a railway track (bed + clearance)
TRAM_CLEAR = 1.7       # ... of a tram track
CAP_H, CAP_ALONG = 0.5, 1.4      # pier cap beam under the deck
DEPTH_PER_SPAN = 1.0 / 20.0      # deck depth by span where no road passes under it
DEPTH_MAX = 1.5
ABUT_ALONG = 1.0       # abutment thickness along the deck
STONE_PARAPET = 1.0    # stone balustrade height over the footway / road edge
STONE_CROWN = 1.0      # stone over the arch crown (deck surface to soffit)
ARCH_RISE = 0.32       # rise of an arch at most this share of its span
ARCH_SPRING = 0.25     # arches spring at least this share of the height over the water / ground
CEILING = 0.2          # m under the road surface: closed face behind the underside strips
STRIPS = 6             # underside strips across a deck (each left to a more important deck covering it)
UNDER_STEP = 0.06      # m a partly covered strip lies under the other deck's underside (> the flicker band)
JOINT_LAP = 0.12       # m a parapet runs into the next bridge piece of its street
LEVEL = 1.0            # another carriageway within this height of the deck edge continues the surface


class RailIndex:
    """Centre lines of tracks (polylines with a clearance radius each) for "is this point on a track"."""
    CELL = 16.0

    def __init__(self, lines=()):
        self.a, self.b, self.r = [], [], []
        for pts, rad in lines:
            p = np.asarray(pts, float)
            if len(p) < 2:
                continue
            self.a.append(p[:-1])
            self.b.append(p[1:])
            self.r.append(np.full(len(p) - 1, float(rad)))
        if self.a:
            self.a, self.b, self.r = np.concatenate(self.a), np.concatenate(self.b), np.concatenate(self.r)
        else:
            self.a, self.b, self.r = np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
        self.cells = {}
        lo = np.floor((np.minimum(self.a, self.b) - self.r[:, None]) / self.CELL).astype(int)
        hi = np.floor((np.maximum(self.a, self.b) + self.r[:, None]) / self.CELL).astype(int)
        for k in range(len(self.a)):
            for cx in range(lo[k, 0], hi[k, 0] + 1):
                for cy in range(lo[k, 1], hi[k, 1] + 1):
                    self.cells.setdefault((cx, cy), []).append(k)

    def __bool__(self):
        return bool(len(self.a))

    def hits(self, xy, extra=0.0):
        xy = np.asarray(xy, float).reshape(-1, 2)
        out = np.zeros(len(xy), bool)
        if not self or not len(xy):
            return out
        for i, key in enumerate(map(tuple, np.floor(xy / self.CELL).astype(int))):
            ks = self.cells.get(key)
            if not ks:
                continue
            ks = np.asarray(ks)
            t, dist, _ = R._project_many(xy[i:i + 1], self.a[ks], self.b[ks])
            out[i] = bool((dist[0] < self.r[ks] + extra).any())
        return out


def rail_lines(ways):
    """(polyline, clearance) of every ground-level railway / tram track (piers keep off them)."""
    from . import railways
    out = []
    for kind, gauge, pts in railways._tracks(ways, trams=True):       # (without trams piers stood in their tracks)
        out.append((np.asarray(pts, float), TRAM_CLEAR if kind == "tram" else RAIL_CLEAR))
    return out


def _quad(mesh, mat, pts, want, uv):
    R._face(mesh, mat, pts, want, uv)


def box(mesh, mat, c, t, n, ha, hc, z0, z1, top=False):
    """A box: centre c (2,), axis t along / n across (unit, 2), half sizes ha / hc, from z0 to z1."""
    c, t, n = (np.asarray(v, float) for v in (c, t, n))
    corners = [c - t * ha - n * hc, c + t * ha - n * hc, c + t * ha + n * hc, c - t * ha + n * hc]
    h = max(z1 - z0, 1e-3)
    for a, b in zip(corners, corners[1:] + corners[:1]):
        mid = (a + b) / 2 - c
        w = float(np.linalg.norm(b - a))
        _quad(mesh, mat, [(*a, z0), (*b, z0), (*b, z1), (*a, z1)], (mid[0], mid[1], 0.0),
              [(0, z0 / 4), (w / 4, z0 / 4), (w / 4, (z0 + h) / 4), (0, (z0 + h) / 4)])
    if top:
        _quad(mesh, mat, [(*p, z1) for p in corners], (0, 0, 1), [(0, 0), (1, 0), (1, 1), (0, 1)])


def _rect_samples(c, t, n, ha, hc, k=3):
    """Points on and inside a rectangle (k x k grid incl. the edges)."""
    u = np.linspace(-1.0, 1.0, k)
    g = np.array([c + t * a * ha + n * b * hc for a in u for b in u])
    return g


# -- deck runs -----------------------------------------------------------------------------------
class Run:
    """The bridge pieces of one street end to end: points P (m, 2), surface Z, distance s, half width
    hw (with flare), unit tangents d, drawn mask, and per point the (road, point) it comes from."""

    def __init__(self, roads, members):
        P, Z, S, HW, D, DW, SRC = [], [], [], [], [], [], []
        self.joints = []        # (road, point) of joint points left out: they take the previous point
        for k, (rj, o, s) in enumerate(members):
            r = roads[rj]
            if k:               # (pieces share their joint point)
                self.joints.append((rj, int(o[0]), len(SRC) - 1))
                o, s = o[1:], s[1:]
                if not len(o):
                    continue
            n = len(r.pts)
            fl = r.flare if r.flare is not None and len(r.flare) == n else np.zeros(n)
            d = r.dirs()
            rev = len(o) > 1 and o[0] > o[-1]
            P.append(r.pts[o])
            Z.append(r.z[o])
            S.append(s)
            HW.append(r.hw + fl[o])
            D.append(-d[o] if rev else d[o])
            DW.append(R.drawn(r)[o])
            SRC += [(rj, int(i)) for i in o]
        self.roads = [rj for rj, _, _ in members]
        self.P, self.Z, self.s = np.concatenate(P), np.concatenate(Z), np.concatenate(S)
        self.hw, self.d, self.dw = np.concatenate(HW), np.concatenate(D), np.concatenate(DW)
        self.src = SRC
        self.stone = all(roads[rj].structure == "stone" for rj in self.roads)

    @property
    def length(self):
        return float(self.s[-1] - self.s[0])


def deck_runs(roads):
    """Every road bridge (not tunnels) as runs of its street's bridge pieces end to end."""
    done, runs = set(), []
    for bi, B in enumerate(roads):
        if bi in done or not B.bridge or B.tunnel or B.z is None or len(B.pts) < 2:
            continue
        parts, s = R._chain_view(roads, bi)
        cur, at = [], 0
        for rj, o in parts:
            o_ = roads[rj]
            ok = o_.bridge and not o_.tunnel and o_.z is not None and len(o_.pts) > 1 and rj not in done
            if ok:
                cur.append((rj, o, s[at:at + len(o)]))
            elif cur:
                runs.append(cur)
                cur = []
            at += len(o)
        if cur:
            runs.append(cur)
        done |= {rj for rj, _ in parts if roads[rj].bridge}
        done.add(bi)
    return [Run(roads, m) for m in runs]


# -- piers ---------------------------------------------------------------------------------------
def _shapes(hw, stone=False):
    """Pier footprints to try, best first: [(offset across, half along, half across)] per column."""
    if stone:      # a masonry pier carries the whole width (its arches spring from it)
        return [[(0.0, PIER_ALONG / 2, hw + R.SKIRT + R.PARAPET[0])]]
    wall = [(0.0, PIER_ALONG / 2, max(1.0, 0.6 * hw))]
    out = [wall]
    if hw > 2.6:
        out.append([(0.55 * hw, PIER_ALONG / 2, 0.6), (-0.55 * hw, PIER_ALONG / 2, 0.6)])
    out.append([(0.0, 0.7, 0.7)])
    return out


def _columns(below, rails, c, t, n, hw, g, top, ha):
    """Single columns wherever there is room across a wide deck: tram tracks and lanes run lengthwise under some
    decks, where neither a wall nor the usual pair of columns finds a place. None if nothing carries it."""
    free = [o for o in np.linspace(-0.85, 0.85, 13) * hw if _free(below, rails, c, t, n, [(o, ha, 0.55)], g, top)]
    if not free:
        return None
    pick = [free[0]]
    for o in free[1:]:
        if o - pick[-1] >= max(3.0, 0.7 * hw):
            pick.append(o)
    if len(pick) == 1 and abs(pick[0]) > 0.45 * hw:
        return None
    return [(float(o), ha, 0.55) for o in pick]


def _free(below, rails, c, t, n, cols, g, top):
    for off, ha, hc in cols:
        q = _rect_samples(c + n * off, t, n, ha, hc)
        if below.hits(q, g - 1.0, top).any():
            return False
        if rails and rails.hits(q).any():
            return False
    return True


def plan_piers(run, ground, below, rails, span=None, along=PIER_ALONG):
    """Pier positions along a run: [(point index, columns)] (see _shapes). Even spacing near `span`,
    each pier moved along the deck (up to PIER_SHIFT of the span) out of carriageways below and off
    tracks; where no place is free the span gets longer."""
    g = run.g
    top = run.Z - R.DECK
    elig = run.dw & np.isfinite(g) & (top - g >= PIER_MIN_H)
    L = run.length
    if span is None:
        span = run.span
    n = max(0, int(round(L / span)) - 1)
    out = []
    if not n or not elig.any():
        return out
    s = run.s - run.s[0]
    for k in range(1, n + 1):
        want = L * k / (n + 1)
        reach = PIER_SHIFT * span
        for sh in sorted(np.arange(-reach, reach + 1e-6, 1.0), key=abs):
            i = int(np.clip(np.searchsorted(s, want + sh), 0, len(s) - 1))
            if not elig[i] or any(abs(s[i] - s[j]) < 0.5 * span for j, _ in out):
                continue
            # (no pier where the deck ends: abutments stand there)
            if s[i] < along + 2.0 or L - s[i] < along + 2.0:
                continue
            n_ = np.array([-run.d[i, 1], run.d[i, 0]])
            hit = None
            for cols in _shapes(run.hw[i], run.stone):
                cols = [(o, max(ha, along / 2), hc) for o, ha, hc in cols]
                if _free(below, rails, run.P[i], run.d[i], n_, cols, g[i], top[i]):
                    hit = cols
                    break
            if hit is None and not run.stone and run.hw[i] > 3.0:
                hit = _columns(below, rails, run.P[i], run.d[i], n_, run.hw[i], g[i], top[i], along / 2)
            if hit is not None:
                out.append((i, hit))
                break
    return sorted(out, key=lambda v: v[0])


# -- build ---------------------------------------------------------------------------------------
def _ground_of(ground, P):
    out = np.full(len(P), np.nan)
    for i, p in enumerate(P):
        v = ground(float(p[0]), float(p[1]))
        if v is not None and np.isfinite(v):
            out[i] = v
    return out


def _over_road(below, run, i0, i1):
    """Does any carriageway pass under the run between points i0..i1 (deck width)?"""
    idx = np.arange(i0, i1 + 1)
    if not len(idx):
        return False
    nrm = np.column_stack([-run.d[idx, 1], run.d[idx, 0]])
    q = np.concatenate([run.P[idx] + nrm * (f * run.hw[idx])[:, None] for f in (-0.9, 0.0, 0.9)])
    z = np.tile(run.Z[idx], 3)
    pr = below._pairs(q, z - 60.0, z + 60.0)
    if pr is None:
        return False
    P_, R_, zr = pr
    return bool(((zr < z[P_] - 1.5) & ~np.isin(R_, run.roads)).any())


def _arch(s, z_top, sa, sb, ga, gb):
    """Soffit heights of a semi-elliptic arch from sa to sb (springing at ground + a little, crown
    STONE_CROWN under the deck), at distances s."""
    L = sb - sa
    zc = float(np.min(z_top)) - STONE_CROWN
    g = min(ga, gb)
    zs = max(g + 0.6, g + ARCH_SPRING * (zc - g), zc - ARCH_RISE * L)
    if zc - zs < 0.4:
        return np.full(len(s), zc)
    f = np.clip(1.0 - ((s - (sa + sb) / 2) / (L / 2)) ** 2, 0.0, 1.0)
    return zs + (zc - zs) * np.sqrt(f)


SLAB_MIN = 0.3         # m: thinnest deck over a road that passes under it with little headroom


def _thin_over_roads(run, bot, every):
    """Where a road below would have less than validate.WALL_HEAD to the underside (a deck end over a
    driveway, a deck that could not be lifted further: deck_clearance), the underside goes up, down to a
    SLAB_MIN slab: the wall rule cut the underside and the fascia out of the road below (Basel deck 978
    over service road 665, 3.7 m)."""
    from . import validate as V
    if not every or not len(run.P):
        return
    nrm = np.column_stack([-run.d[:, 1], run.d[:, 0]])
    u = np.linspace(-1.0, 1.0, 5)
    w = run.hw + R.SKIRT + R.PARAPET[0]
    q = (run.P[:, None, :] + nrm[:, None, :] * (u[None, :] * w[:, None])[:, :, None]).reshape(-1, 2)
    own = np.repeat(np.arange(len(run.P)), len(u))
    pr = every._pairs(q, bot[own] - V.WALL_HEAD - 0.1, bot[own])
    if pr is None:
        return
    P_, R_, zr = pr
    k = own[P_]
    m = (zr < run.Z[k] - 1.0) & (zr + V.WALL_HEAD + 0.05 > bot[k]) & ~np.isin(R_, run.roads)
    if not m.any():
        return
    need = np.full(len(run.P), -np.inf)
    np.maximum.at(need, k[m], zr[m] + V.WALL_HEAD + 0.05)
    up = np.isfinite(need)
    bot[up] = np.maximum(bot[up], np.minimum(run.Z[up] - SLAB_MIN, need[up]))


def plan(roads, ground, index=None, rails=None):
    """Per run: piers, spans, depth / soffit per point. Returns (runs, bottom {road: underside z per
    point}, stone {road: bool})."""
    from . import validate as V
    below = V.Carriageways(roads, inset=-PIER_CLEAR)
    rails = rails if isinstance(rails, RailIndex) else RailIndex(rails or ())
    runs = deck_runs(roads)
    every = V.Carriageways(roads)
    bottom = {}
    for run in runs:
        run.g = _ground_of(ground, run.P)
        h = run.Z - run.g
        long_ = run.length > LONG_LEN and np.nanmedian(h) > LONG_H if np.isfinite(h).any() else False
        run.span = SPAN_ARCH if run.stone else (SPAN_LONG if long_ else SPAN)
        along = PIER_ALONG
        if run.stone:
            along = float(np.clip(0.14 * run.span, 2.2, 4.0))
        run.piers = plan_piers(run, ground, below, rails, along=along)
        run.along = along
        # spans between the run ends and the piers: depth (or arch) per span
        bounds = [0] + [i for i, _ in run.piers] + [len(run.P) - 1]
        bot = run.Z - R.DECK
        run.arch = np.zeros(len(run.P), bool)
        s = run.s
        for a, b in zip(bounds[:-1], bounds[1:]):
            if b <= a:
                continue
            L = float(s[b] - s[a])
            if _over_road(below, run, a, b):
                continue                          # (DECK: the headroom rule counts with it)
            sl = slice(a, b + 1)
            ga = run.g[a] if np.isfinite(run.g[a]) else run.Z[a] - 5.0
            gb = run.g[b] if np.isfinite(run.g[b]) else run.Z[b] - 5.0
            if run.stone and L > 6.0:
                sa = s[a] + (along / 2 if a > 0 else 0.0)
                sb = s[b] - (along / 2 if b < len(s) - 1 else 0.0)
                if sb - sa > 4.0:
                    za = _arch(s[sl], run.Z[sl], sa, sb, ga, gb)
                    za = np.where((s[sl] < sa) | (s[sl] > sb), min(za.min(), run.Z[sl].min() - STONE_CROWN), za)
                    bot[sl] = np.minimum(bot[sl], za)
                    run.arch[sl] = True
                    continue
            depth = float(np.clip(L * DEPTH_PER_SPAN, R.DECK, DEPTH_MAX))
            gl = np.where(np.isfinite(run.g[sl]), run.g[sl], -np.inf)
            # (never into the ground: a low deck stays DECK deep)
            bot[sl] = np.minimum(bot[sl], np.maximum(run.Z[sl] - depth, np.minimum(run.Z[sl] - R.DECK, gl + 0.3)))
        _thin_over_roads(run, bot, every)
        run.bot = bot
        for (rj, i), b in list(zip(run.src, bot)) + [((rj, i), bot[k]) for rj, i, k in run.joints]:
            if rj not in bottom:
                bottom[rj] = np.full(len(roads[rj].z), np.inf)
            bottom[rj][i] = min(bottom[rj][i], b)
    for rj, b in bottom.items():      # (points of no run: a plain slab)
        bottom[rj] = np.where(np.isfinite(b), b, roads[rj].z - R.DECK)
    return runs, bottom, below, rails


def _level_blocked(every, roads, ri, q, z, tol=LEVEL):
    """Points q (n, 2) where another drivable carriageway (not ri, not the deck pieces of its own
    street) lies within tol of height z: the surface carries on there (no parapet). The street's
    ground pieces count: where the street goes on beside the deck end (a bend, a wider street) the
    railing stood in its carriageway."""
    out = np.zeros(len(q), bool)
    if not len(q) or not every:
        return out
    pr = every._pairs(q, z - 60.0, z + 60.0)
    if pr is None:
        return out
    P_, R_, zr = pr
    own = (ri,) + tuple(k for k in roads[ri].linked if roads[k].bridge)
    mine = np.isin(R_, own)
    ok = ~mine & (np.abs(zr - z[P_]) < tol)
    out[P_[ok]] = True
    return out


def _on_footway(roads, bix, ri, q, z, margin=0.15, tol=LEVEL):
    """Points q (n, 2) on the footway of another deck at about height z (pieces of the same street too, away
    from their ends): the end of a parapet stood as a loose block in the footway beside (Hardbruecke)."""
    out = np.zeros(len(q), bool)
    if not len(q):
        return out
    lo, hi = q.min(axis=0) - 25.0, q.max(axis=0) + 25.0
    for k in bix:
        o = roads[k]
        walks = getattr(o, "walks", None) or {}
        if k == ri or not walks or (o.pts.min(axis=0) > hi).any() or (o.pts.max(axis=0) < lo).any():
            continue
        a, e = o.pts[:-1], np.diff(o.pts, axis=0)
        ln = np.maximum(np.linalg.norm(e, axis=1), 1e-9)
        s = np.concatenate([[0.0], np.cumsum(ln)])
        fl = o.flare if o.flare is not None and len(o.flare) == len(o.pts) else np.zeros(len(o.pts))
        w = q[:, None, :] - a[None]
        t = (w * e).sum(axis=2) / ln ** 2
        tc = np.clip(t, 0.0, 1.0)
        m = np.argmin(np.linalg.norm(w - e[None] * tc[..., None], axis=2), axis=1)
        r_ = np.arange(len(q))
        tm = tc[r_, m]
        off = (e[m, 0] * w[r_, m, 1] - e[m, 1] * w[r_, m, 0]) / ln[m]       # + = left
        at = s[m] + tm * ln[m]
        inside = (at > 0.3) & (at < s[-1] - 0.3)
        edge = o.hw + fl[m] * (1 - tm) + fl[m + 1] * tm
        zo = o.z[m] * (1 - tm) + o.z[m + 1] * tm
        ww = np.where(off > 0, walks.get(1.0, 0.0), walks.get(-1.0, 0.0))
        out |= inside & (np.abs(off) > edge - margin) & (np.abs(off) < edge + ww - margin) & (np.abs(zo - z) < tol)
    return out


NARROW = (0.3, 0.7, 1.1, 1.5)   # m beyond a deck's parapet line where another carriageway makes the slit a joint
STUB = 5                # segments: a shorter piece of parapet between two open stretches stood loose on the road


def _joint(every, roads, ri, pts, out, off, z):
    """Where another carriageway at about this level begins within NARROW beyond the edge line (pts + out * off):
    (distance from the axis to a point surely on it, its height there), NaN elsewhere."""
    w, zo = np.full(len(pts), np.nan), np.full(len(pts), np.nan)
    if not every:
        return w, zo
    own = (ri,) + tuple(k for k in roads[ri].linked if roads[k].bridge)
    for g in NARROW:
        todo = np.flatnonzero(np.isnan(w))
        if not len(todo):
            break
        pr = every._pairs(pts[todo] + out[todo] * (off[todo] + g)[:, None], z[todo] - 60.0, z[todo] + 60.0)
        if pr is None:
            continue
        P_, R_, zr = pr
        ok = ~np.isin(R_, own) & (np.abs(zr - z[todo][P_]) < LEVEL)
        for k, h in zip(P_[ok], zr[ok]):
            i = todo[k]
            if np.isnan(w[i]) or h > zo[i]:
                w[i], zo[i] = off[i] + g, h
    return w, zo


def _no_stubs(blocked, short=STUB):
    """Open stretches of fewer than `short` segments between two blocked ones get no parapet."""
    b = blocked.copy()
    open_ = np.flatnonzero(~blocked)
    if len(open_):
        for run in np.split(open_, np.flatnonzero(np.diff(open_) > 1) + 1):
            if run[0] > 0 and run[-1] < len(b) - 1 and len(run) - 1 < short:
                b[run] = True
    return b


def stone_roads(roads) -> set:
    return {rj for run in deck_runs(roads) if run.stone for rj in run.roads}


def steel_edge(r, side, stone=False) -> bool:
    """Guard rail instead of a parapet: outside built-up areas, not on stone bridges or beside a footway."""
    if stone or r.surface != "asphalt" or (getattr(r, "walks", None) or {}).get(side):
        return False
    return r.urban is None or not len(r.urban) or float(np.mean(r.urban)) < 0.5


def build(roads, ground, index=None, rails=None, log=None, beside=None, steel=None) -> Mesh:
    """Deck undersides, parapets with railings, piers, abutments and arches for every road bridge.
    ground(x, y) -> height. rails: [(polyline, clearance)] of tracks piers keep off (rail_lines).
    beside: mesh of tram decks joined to the road decks (no parapet between the two).
    steel: guardrails.Decks; edges outside built-up areas get a low edge beam and are listed there for a
    steel guard rail that runs on beyond both ends of the bridge (else a concrete parapet with a railing)."""
    from . import validate as V
    if beside is not None and not beside.is_empty():
        from .signage import DrawnSurface
        beside = DrawnSurface(None, None, meshes=[beside])
    else:
        beside = None
    mesh = Mesh()
    runs, bottom, below, rails = plan(roads, ground, index, rails)
    bix = [k for k, o in enumerate(roads) if o.bridge and not o.tunnel and o.z is not None and len(o.pts) > 1]
    decks = V.Carriageways(roads, bix, inset=0.0)
    # (a deck's underside reaches past its carriageway: skirt + parapet)
    foot = V.Carriageways(roads, bix, inset=-(R.SKIRT + R.PARAPET[0] - 0.05))
    every = V.Carriageways(roads, inset=-0.3)
    stone_of = {rj: run.stone for run in runs for rj in run.roads}
    arch_of = {}
    for run in runs:
        for (rj, i), a in zip(run.src, run.arch):
            arch_of.setdefault(rj, np.zeros(len(roads[rj].pts), bool))[i] |= a
    n_par = n_open = 0
    for ri in bix:
        r = roads[ri]
        if r.keep is not None and not r.keep.any():
            continue
        n = len(r.pts)
        d = r.dirs()
        left = np.column_stack([-d[:, 1], d[:, 0]])
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(r.pts, axis=0), axis=1))])
        z = r.z
        bot = bottom.get(ri, z - R.DECK)
        stone = stone_of.get(ri, False)
        pmat = "irl_plinth" if stone else "irl_concrete"
        walks = getattr(r, "walks", {}) or {}
        cutc = r.cut if r.cut is not None and len(r.cut) == n else None
        fl = r.flare if r.flare is not None and len(r.flare) == n else np.zeros(n)
        shown = R.drawn(r) if r.keep is not None else np.ones(n, bool)
        # parapets: wherever no other drivable surface carries on at about the deck's level beside the
        # edge (a junction on the deck, a ramp merging, the next deck of a group); a road far below does
        # not count (Zuerich: 436 m of deck edge 8 m over the street had no parapet)
        blocked = {}
        for side in (-1.0, 1.0):
            q = r.pts + side * left * (r.hw + fl + R.SKIRT + walks.get(side, 0.0) + R.PARAPET[0] / 2)[:, None]
            blocked[side] = _level_blocked(every, roads, ri, q, z) | _on_footway(roads, bix, ri, q, z)
            if beside is not None:
                blocked[side] |= np.abs(np.nan_to_num(beside.height(q, near=z), nan=-1e6) - z) < LEVEL
            # a slit of a hand to 1.5 m between two carriageways is a joint: closed flush, no parapet in it (pieces
            # of parapet stood in the middle of the Hardbruecke like invisible walls)
            line = r.hw + fl + R.SKIRT + walks.get(side, 0.0) + R.PARAPET[0] / 2
            wj, zj = _joint(every, roads, ri, r.pts, side * left, line, z)
            slit = np.isfinite(wj) & ~blocked[side]
            blocked[side] |= slit
            for i in np.flatnonzero(slit[:-1] | slit[1:]):
                a_, b_ = (i if slit[i] else i + 1), (i + 1 if slit[i + 1] else i)
                e0, e1 = r.pts[i] + side * left[i] * (r.hw + fl[i] - 0.1), r.pts[i + 1] + side * left[i + 1] * (r.hw + fl[i + 1] - 0.1)
                f0, f1 = r.pts[i] + side * left[i] * wj[a_], r.pts[i + 1] + side * left[i + 1] * wj[b_]
                ze0, ze1 = (float(r.cross_z(np.array([k]), np.array([[side * r.hw]]))[0, 0]) - 0.015 for k in (i, i + 1))
                _quad(mesh, "pave_asphalt", [(*e0, ze0), (*e1, ze1), (*f1, zj[b_] - 0.015), (*f0, zj[a_] - 0.015)], (0, 0, 1),
                      [(s[i] / 4, 0), (s[i + 1] / 4, 0), (s[i + 1] / 4, 0.4), (s[i] / 4, 0.4)])
            blocked[side] = _no_stubs(blocked[side])
        rank = R._key(roads, ri)
        own_bridges = [ri] + [k for k in r.linked if roads[k].bridge]
        low = {side: steel is not None and steel_edge(r, side, stone) for side in (-1.0, 1.0)}
        edge = {-1.0: np.zeros(n - 1, bool), 1.0: np.zeros(n - 1, bool)}
        for i in range(n - 1):
            j = i + 1
            for side in (-1.0, 1.0):
                if blocked[side][i] or blocked[side][j] or (cutc is not None and (
                        np.isfinite(cutc[i, int(side > 0)]) or np.isfinite(cutc[j, int(side > 0)]))):
                    continue
                off_in = r.hw + R.SKIRT + walks.get(side, 0.0)
                oi_, oj_ = off_in + fl[i], off_in + fl[j]
                zw = (0.12 + 0.02 * walks[side]) if side in walks else 0.0     # standing on the footway
                ph = STONE_PARAPET if stone else (guardrails.EDGE_BEAM if low[side] else R.PARAPET[1])
                edge[side][i] = True
                top_i, top_j = z[i] + zw + ph, z[j] + zw + ph
                pi_i, pi_j = r.pts[i] + side * left[i] * oi_, r.pts[j] + side * left[j] * oj_
                po_i = r.pts[i] + side * left[i] * (oi_ + R.PARAPET[0])
                po_j = r.pts[j] + side * left[j] * (oj_ + R.PARAPET[0])
                out = np.r_[side * left[i], 0.0]
                # (into the next piece of the street a little: their directions differ by a degree or
                # two, which left a slit through parapet and railing at every joint)
                along = d[i] * JOINT_LAP
                if i == 0 and len(own_bridges) > 1:
                    pi_i, po_i = pi_i - along, po_i - along
                if j == n - 1 and len(own_bridges) > 1:
                    pi_j, po_j = pi_j + along, po_j + along
                bot_i, bot_j = bot[i], bot[j]
                u0, u1 = s[i] / 2, s[j] / 2
                _quad(mesh, pmat, [(*pi_i, z[i] - 0.15), (*pi_j, z[j] - 0.15), (*pi_j, top_j), (*pi_i, top_i)],
                      -out, [(u0, 0), (u1, 0), (u1, 0.25), (u0, 0.25)])
                _quad(mesh, pmat, [(*pi_i, top_i), (*pi_j, top_j), (*po_j, top_j), (*po_i, top_i)],
                      (0, 0, 1), [(u0, 0), (u1, 0), (u1, 0.2), (u0, 0.2)])
                # outer face (fascia, on stone bridges the spandrel) down to the underside
                _quad(mesh, pmat, [(*po_i, bot_i), (*po_j, bot_j), (*po_j, top_j), (*po_i, top_i)],
                      out, [(u0, bot_i / 2), (u1, bot_j / 2), (u1, top_j / 2), (u0, top_i / 2)])
                n_par += 1
                # (closed where it begins and ends: one looked into the hollow wall)
                for c_, pi_, po_, zt, b_, w_ in ((i, pi_i, po_i, top_i, bot_i, -1.0), (j, pi_j, po_j, top_j, bot_j, 1.0)):
                    k_ = i - 1 if w_ < 0 else j
                    if 0 <= k_ < n - 1 and not (blocked[side][k_] or blocked[side][k_ + 1]):
                        continue
                    _quad(mesh, pmat, [(*pi_, b_), (*po_, b_), (*po_, zt), (*pi_, zt)], (*(d[c_] * w_), 0.0),
                          [(0, b_ / 2), (0.15, b_ / 2), (0.15, zt / 2), (0, zt / 2)])
                if not stone and not low[side]:
                    rp_i = r.pts[i] + side * left[i] * (oi_ + 0.12)
                    rp_j = r.pts[j] + side * left[j] * (oj_ + 0.12)
                    q = [(*rp_i, top_i), (*rp_j, top_j), (*rp_j, top_j + R.RAIL), (*rp_i, top_i + R.RAIL)]
                    for w_ in (out, -out):
                        _quad(mesh, "irl_d_railing", q, w_, [(s[i], 0), (s[j], 0), (s[j], 1), (s[i], 1)])
            if not (shown[i] or shown[j]):
                continue
            # underside: in strips across; a strip another (more important) deck of the group covers at
            # about this level is left to that deck (two undersides 1 cm apart flickered)
            wl = r.hw + R.SKIRT + walks.get(1.0, 0.0) + R.PARAPET[0]
            wr = r.hw + R.SKIRT + walks.get(-1.0, 0.0) + R.PARAPET[0]
            wl_i, wl_j, wr_i, wr_j = wl + fl[i], wl + fl[j], wr + fl[i], wr + fl[j]
            if cutc is not None:    # (beside a road at another level the deck ends at the level wall)
                wl_i, wl_j = min(wl_i, cutc[i, 1]), min(wl_j, cutc[j, 1])
                wr_i, wr_j = min(wr_i, -cutc[i, 0]), min(wr_j, -cutc[j, 0])
            # a ceiling right under the road surface behind the strips: decks of one group have their
            # undersides at slightly different heights, through the slits between them the sky showed
            # (a road surface has no back)
            c_ = [(*(r.pts[i] + left[i] * wl_i), z[i] - CEILING), (*(r.pts[j] + left[j] * wl_j), z[j] - CEILING),
                  (*(r.pts[j] - left[j] * wr_j), z[j] - CEILING), (*(r.pts[i] - left[i] * wr_i), z[i] - CEILING)]
            _quad(mesh, pmat, c_, (0, 0, -1), [(s[i] / 4, wl_i / 4), (s[j] / 4, wl_j / 4), (s[j] / 4, -wr_j / 4), (s[i] / 4, -wr_i / 4)])
            fr = np.linspace(0.0, 1.0, STRIPS + 1)
            oi = -wr_i + fr * (wl_i + wr_i)
            oj = -wr_j + fr * (wl_j + wr_j)
            # test points per strip: its centre and its 4 corners (pulled 5 cm inwards)
            pts_ = []
            for k in range(STRIPS):
                ca, cb = oi[k] + 0.05, oi[k + 1] - 0.05
                da, db = oj[k] + 0.05, oj[k + 1] - 0.05
                pts_ += [(r.pts[i] + r.pts[j]) / 2 + (left[i] + left[j]) / 2 * ((ca + cb + da + db) / 4),
                         r.pts[i] + left[i] * ca, r.pts[i] + left[i] * cb,
                         r.pts[j] + left[j] * da, r.pts[j] + left[j] * db]
            pts_ = np.array(pts_)
            zc_ = np.full(len(pts_), (z[i] + z[j]) / 2)
            cov = np.zeros(len(pts_), bool)
            if foot:
                pr = foot._pairs(pts_, zc_ - 60.0, zc_ + 60.0)
                if pr is not None:
                    P_, R_, zr = pr
                    better = np.array([R._key(roads, k) > rank for k in R_], bool) if len(R_) else np.zeros(0, bool)
                    ok = better & (np.abs(zr - zc_[P_]) < LEVEL) & ~np.isin(R_, own_bridges)
                    cov[P_[ok]] = True
            cov = cov.reshape(STRIPS, 5)
            for k in range(STRIPS):
                if cov[k].all():        # (three of four corners left wedges of sky between two decks)
                    continue            # (the more important deck's underside is there)
                # partly under the other deck: a little lower, never coplanar with its underside
                dz = UNDER_STEP if cov[k].any() else 0.0
                a_i, b_i = r.pts[i] + left[i] * oi[k + 1], r.pts[i] + left[i] * oi[k]
                a_j, b_j = r.pts[j] + left[j] * oj[k + 1], r.pts[j] + left[j] * oj[k]
                _quad(mesh, pmat, [(*a_i, bot[i] - dz), (*a_j, bot[j] - dz), (*b_j, bot[j] - dz), (*b_i, bot[i] - dz)], (0, 0, -1),
                      [(s[i] / 4, oi[k + 1] / 4), (s[j] / 4, oj[k + 1] / 4), (s[j] / 4, oj[k] / 4), (s[i] / 4, oi[k] / 4)])
        for side in (-1.0, 1.0):
            if not low[side]:
                continue
            for run in R._runs(edge[side]):
                idx = np.arange(run.start, run.stop + 1)
                hw = r.hw + fl[idx]
                steel.append((r.pts[idx] + side * left[idx] * (hw + guardrails.OFF)[:, None],
                              np.array([guardrails._edge_z(r, side, int(q), w) for q, w in zip(idx, hw)]), side * left[idx]))
                steel.edges.add((ri, side))
    n_piers = n_abut = 0
    for run in runs:
        pm = "irl_plinth" if run.stone else "irl_concrete"
        for i, cols in run.piers:
            c, t = run.P[i], run.d[i]
            nn = np.array([-t[1], t[0]])
            g = run.g[i]
            top = run.bot[i] if run.arch[i] else min(run.Z[i] - R.DECK, run.bot[i])
            pt = top - (CAP_H if not run.stone else 0.0)
            for off, ha, hc in cols:
                box(mesh, pm, c + nn * off, t, nn, ha, hc, g - 1.0, pt)
            if not run.stone:
                # cap beam across the deck (not where it would hang into a road below)
                hcap = max(abs(o) + hc for o, _, hc in cols)
                hcap = min(max(hcap, 0.8 * run.hw[i]), run.hw[i] + R.SKIRT)
                q = _rect_samples(c, t, nn, CAP_ALONG / 2, hcap)
                if not below.hits(q, pt, top).any():
                    box(mesh, pm, c, t, nn, CAP_ALONG / 2, hcap, pt, top)
                else:
                    for off, ha, hc in cols:
                        box(mesh, pm, c + nn * off, t, nn, ha, hc, pt, top)
            n_piers += 1
        # abutments where a run ends above the ground (closes the slab end and the gap under it)
        for end, inward in ((0, 1.0), (len(run.P) - 1, -1.0)):
            g = run.g[end]
            if not run.dw[end] or not np.isfinite(g):
                continue
            b = run.bot[end]
            if not (0.3 < b - g < 8.0):
                continue
            t = run.d[end] * inward
            nn = np.array([-t[1], t[0]])
            hc = run.hw[end] + R.SKIRT + R.PARAPET[0]
            c = run.P[end] + t * ABUT_ALONG / 2
            if below.hits(_rect_samples(c, t, nn, ABUT_ALONG / 2, hc), g - 1.0, run.Z[end] - 0.15).any():
                continue
            box(mesh, pm, c, t, nn, ABUT_ALONG / 2, hc, g - 1.0, run.Z[end] - 0.15)
            n_abut += 1
    if log is not None:
        n_arch = sum(len(R._runs(run.arch)) for run in runs if run.stone)
        log(f"Bridges: {len(runs)} decks, {n_piers} piers, {n_abut} abutments"
            + (f", {n_arch} stone arch runs" if n_arch else ""))
    global LAST
    LAST = {"runs": len(runs), "piers": n_piers, "abutments": n_abut}
    return mesh


LAST = None


# -- decks that carry no road (railway viaducts) ---------------------------------------------------
VIADUCT_WALL = 1.0     # parapet of a rail viaduct over the slab top


class _Line:
    """A deck run that is no road: points P, slab top Z, half width hw (piers / abutments as roads)."""

    def __init__(self, P, Z, hw):
        self.P, self.Z = np.asarray(P, float), np.asarray(Z, float)
        d = np.gradient(self.P, axis=0)
        self.d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        self.s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(self.P, axis=0), axis=1))]
        self.hw = np.full(len(self.P), float(hw))
        self.dw = np.ones(len(self.P), bool)
        self.roads, self.src, self.joints, self.stone = [], [], [], False

    @property
    def length(self):
        return float(self.s[-1] - self.s[0])


def viaduct(mesh, P, Z, half, ground, below, rails, walls=(True, True), mat="irl_concrete", cw=None,
            alone=None, solid=0.0, drop=None):
    """Concrete deck of a railway corridor on a bridge: slab with its top at Z (n,) and half widths
    half = (left, right) (scalars or per point), DECK deep, parapets on the sides `walls` (left, right; each
    a bool or one per segment),
    piers that keep off roads and tracks below (plan_piers), abutments at the ends that stand above the
    ground. cw (validate.Carriageways): slab segments whose slab or parapet would stand in a carriageway
    (WALL_LOW .. WALL_HEAD over it: a viaduct end coming down onto a street) are left out. alone: per point, False
    where another deck carries it (no pier, no abutment there). solid: where the slab lies less than this over the
    ground it is closed down to it. drop: segments another slab already covers. Returns
    (number of piers, per segment: built)."""
    from . import validate as V
    P, Z = np.asarray(P, float), np.asarray(Z, float)
    if len(P) < 2:
        return 0, np.zeros(0, bool)
    hl = np.broadcast_to(np.asarray(half[0], float), (len(P),)).copy()
    hr = np.broadcast_to(np.asarray(half[1], float), (len(P),)).copy()
    run = _Line(P, Z, float(max(hl.max(), hr.max())))
    left = np.column_stack([-run.d[:, 1], run.d[:, 0]])
    s = run.s
    bot = Z - R.DECK
    keep = np.ones(len(P) - 1, bool) if drop is None else ~np.asarray(drop, bool)
    run.g = _ground_of(ground, P)
    walls = [np.broadcast_to(np.asarray(w, bool), (len(P) - 1,)) for w in walls]
    alone = np.ones(len(P), bool) if alone is None else np.asarray(alone, bool)
    if cw is not None and cw:
        u = np.linspace(-1.0, 1.0, 5)
        for i in range(len(P) - 1):
            j = i + 1
            q = []
            for k_, f in ((i, 0.0), (j, 0.0), (i, 0.5)):
                c = P[k_] if f == 0.0 else (P[i] + P[j]) / 2
                q += [c + left[k_] * (x * (hl[k_] if x > 0 else hr[k_])) for x in u]
            q = np.array(q)
            zlo = np.full(len(q), min(bot[i], bot[j]))
            zhi = np.full(len(q), max(Z[i], Z[j]) + VIADUCT_WALL)
            if cw.hits(q, zlo, zhi).any():
                keep[i] = False
    if solid:
        low = np.isfinite(run.g) & (Z - run.g < solid)
        if below is not None and low.any():       # (never closed over a street that passes under it)
            for sg in (-1.0, 0.0, 1.0):
                q = P + left * (sg * np.where(sg > 0, hl, hr))[:, None]
                low &= ~below.hits(q, run.g - 1.0, bot)
        bot = np.where(low, np.minimum(bot, run.g - 0.4), bot)
        for i in np.flatnonzero(low[:-1] != low[1:]):      # the face where the solid part ends
            k_ = i if low[i] else i + 1
            if not (keep[max(k_ - 1, 0)] or keep[min(k_, len(keep) - 1)]):
                continue
            t_ = run.d[k_] * (1.0 if low[i] else -1.0)
            e_, f_ = P[k_] + left[k_] * hl[k_], P[k_] - left[k_] * hr[k_]
            _quad(mesh, mat, [(*e_, bot[k_]), (*f_, bot[k_]), (*f_, Z[k_]), (*e_, Z[k_])], (*t_, 0.0),
                  [(0, 0), (1, 0), (1, 1), (0, 1)])
            bot[i + 1 if low[i] else i] = Z[i + 1 if low[i] else i] - R.DECK
    for i in range(len(P) - 1):
        if not keep[i]:
            continue
        j = i + 1
        a_i, b_i, a_j, b_j = P[i] + left[i] * hl[i], P[i] - left[i] * hr[i], P[j] + left[j] * hl[j], P[j] - left[j] * hr[j]
        _quad(mesh, mat, [(*a_i, Z[i]), (*a_j, Z[j]), (*b_j, Z[j]), (*b_i, Z[i])], (0, 0, 1),
              [(s[i] / 4, 0), (s[j] / 4, 0), (s[j] / 4, 1), (s[i] / 4, 1)])
        _quad(mesh, mat, [(*a_i, bot[i]), (*a_j, bot[j]), (*b_j, bot[j]), (*b_i, bot[i])], (0, 0, -1),
              [(s[i] / 4, 0), (s[j] / 4, 0), (s[j] / 4, 1), (s[i] / 4, 1)])
        for side, w, hi_, hj_ in ((1.0, walls[0][i], hl[i], hl[j]), (-1.0, walls[1][i], hr[i], hr[j])):
            out = np.r_[side * left[i], 0.0]
            e_i, e_j = P[i] + side * left[i] * hi_, P[j] + side * left[j] * hj_
            top_i, top_j = (Z[i] + VIADUCT_WALL, Z[j] + VIADUCT_WALL) if w else (Z[i], Z[j])
            _quad(mesh, mat, [(*e_i, bot[i]), (*e_j, bot[j]), (*e_j, top_j), (*e_i, top_i)], out,
                  [(s[i] / 2, bot[i] / 2), (s[j] / 2, bot[j] / 2), (s[j] / 2, top_j / 2), (s[i] / 2, top_i / 2)])
            if w:
                f_i, f_j = e_i - side * left[i] * 0.25, e_j - side * left[j] * 0.25
                _quad(mesh, mat, [(*f_i, Z[i]), (*f_j, Z[j]), (*f_j, top_j), (*f_i, top_i)], -out,
                      [(s[i] / 2, 0), (s[j] / 2, 0), (s[j] / 2, 0.3), (s[i] / 2, 0.3)])
                _quad(mesh, mat, [(*f_i, top_i), (*f_j, top_j), (*e_j, top_j), (*e_i, top_i)], (0, 0, 1),
                      [(s[i] / 2, 0), (s[j] / 2, 0), (s[j] / 2, 0.1), (s[i] / 2, 0.1)])
    long_ = run.length > LONG_LEN and np.isfinite(run.g).any() and np.nanmedian(Z - run.g) > LONG_H
    run.span = SPAN_LONG if long_ else SPAN
    built = np.r_[keep, False] | np.r_[False, keep]
    run.dw = built
    # (piers and abutments under the middle of the slab: a corridor is wider on the side of its tracks)
    run.P = P + left * ((hl - hr) / 2)[:, None]
    run.hw = (hl + hr) / 2
    piers = plan_piers(run, ground, below, rails) if below is not None else []
    piers = [(i, cols) for i, cols in piers if alone[i]]
    for i, cols in piers:
        t = run.d[i]
        nn = np.array([-t[1], t[0]])
        for off, ha, hc in cols:
            box(mesh, mat, run.P[i] + nn * off, t, nn, ha, hc, run.g[i] - 1.0, bot[i])
    for end, inward in ((0, 1.0), (len(P) - 1, -1.0)):
        g = run.g[end]
        if not built[end] or not alone[end] or not np.isfinite(g) or not (0.3 < bot[end] - g < 8.0):
            continue
        t = run.d[end] * inward
        nn = np.array([-t[1], t[0]])
        c = run.P[end] + t * ABUT_ALONG / 2
        hc = run.hw[end]
        if below is not None and below.hits(_rect_samples(c, t, nn, ABUT_ALONG / 2, hc), g - 1.0, bot[end]).any():
            continue
        box(mesh, mat, c, t, nn, ABUT_ALONG / 2, hc, g - 1.0, bot[end])
    return len(piers), keep
