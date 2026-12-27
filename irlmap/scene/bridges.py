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


def box(mesh, mat, c, t, n, ha, hc, z0, z1, top=False, bottom=False):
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
    if bottom:                  # (hangs in the air: without it one looks into it, and wires pass through)
        _quad(mesh, mat, [(*p, z0) for p in corners], (0, 0, -1), [(0, 0), (1, 0), (1, 1), (0, 1)])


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


NARROW = (0.3, 0.7, 1.1, 1.5)   # m beyond a deck's parapet line where another carriageway makes the slit a joint


def stone_roads(roads) -> set:
    return {rj for run in deck_runs(roads) if run.stone for rj in run.roads}


def steel_edge(r, side, stone=False) -> bool:
    """Guard rail instead of a parapet: outside built-up areas, not on stone bridges or beside a footway."""
    if stone or r.surface != "asphalt" or (getattr(r, "walks", None) or {}).get(side):
        return False
    return r.urban is None or not len(r.urban) or float(np.mean(r.urban)) < 0.5


def build(roads, ground, index=None, rails=None, log=None, beside=None, steel=None, strips=()) -> Mesh:
    """Bodies (scene/decks.py: parapets, faces, undersides), piers, abutments and arches of every road bridge.
    ground(x, y) -> height. rails: [(polyline, clearance)] of tracks piers keep off (rail_lines).
    beside: mesh of the finished paving (no parapet where it carries on at the deck's level); strips: the tram decks
    (decks.Strip) that are one body with the road decks.
    steel: guardrails.Decks; edges outside built-up areas get a low edge beam and are listed there for a
    steel guard rail that runs on beyond both ends of the bridge (else a concrete parapet with a railing)."""
    from . import decks
    from . import validate as V
    mesh = Mesh()
    runs, bottom, below, rails = plan(roads, ground, index, rails)
    stone = {rj for run in runs if run.stone for rj in run.roads}
    F = decks.Field(decks.road_strips(roads, bottom, stone, lambda r, side, st: steel is not None and steel_edge(r, side, st))
                    + list(strips))
    level = decks.level_test([V.Carriageways(roads, [k for k in V.wall_roads(roads) if not roads[k].bridge], inset=-0.1)],
                             [beside])
    st = decks.shell(F, mesh, level, lambda q: _ground_of(ground, q), steel,
                     over=decks.lane_below(V.Carriageways(roads, inset=-0.3)), keep_off=rails)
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
                    box(mesh, pm, c, t, nn, CAP_ALONG / 2, hcap, pt, top, bottom=True)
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
        log(f"Bridges: {len(runs)} decks, {st['wall'] / 1000:.2f} km of parapet in {st['pieces']} pieces, {n_piers} piers, "
            f"{n_abut} abutments"
            + (f", {n_arch} stone arch runs" if n_arch else ""))
    global LAST
    LAST = {"runs": len(runs), "piers": n_piers, "abutments": n_abut, **st}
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


def clear_of_lanes(P, Z, hl, hr, cw):
    """Per segment: a slab with its top at Z and its parapets stand in no carriageway."""
    P, Z = np.asarray(P, float), np.asarray(Z, float)
    keep = np.ones(max(len(P) - 1, 0), bool)
    if cw is None or not cw or len(P) < 2:
        return keep
    d = _Line(P, Z, 1.0).d
    left = np.column_stack([-d[:, 1], d[:, 0]])
    u = np.linspace(-1.0, 1.0, 5)
    half = np.where(u[None] > 0, np.asarray(hl)[:, None], np.asarray(hr)[:, None]) * u[None]
    q = (P[:, None] + left[:, None] * half[..., None]).reshape(-1, 2)
    hit = cw.hits(q, np.repeat(Z - R.DECK, 5), np.repeat(Z + VIADUCT_WALL, 5)).reshape(-1, 5).any(axis=1)
    return ~(hit[:-1] | hit[1:])


def supports(mesh, P, Z, half, ground, below, rails, mat="irl_concrete", alone=None):
    """Piers (off roads and tracks below: plan_piers) and abutments of a deck that carries no road: top at Z, half
    widths (left, right), alone: per point, False where another deck carries it. -> number of piers."""
    P, Z = np.asarray(P, float), np.asarray(Z, float)
    if len(P) < 2:
        return 0
    hl, hr = (np.broadcast_to(np.asarray(h, float), (len(P),)) for h in half)
    run = _Line(P, Z, 1.0)
    left = np.column_stack([-run.d[:, 1], run.d[:, 0]])
    run.g = _ground_of(ground, P)
    alone = np.ones(len(P), bool) if alone is None else np.asarray(alone, bool)
    bot = Z - R.DECK
    long_ = run.length > LONG_LEN and np.isfinite(run.g).any() and np.nanmedian(Z - run.g) > LONG_H
    run.span = SPAN_LONG if long_ else SPAN
    # (under the middle of the slab: a corridor is wider on the side of its tracks)
    run.P, run.hw = P + left * ((hl - hr) / 2)[:, None], (hl + hr) / 2
    piers = [q for q in plan_piers(run, ground, below, rails) if alone[q[0]]] if below is not None else []
    for i, cols in piers:
        t = run.d[i]
        nn = np.array([-t[1], t[0]])
        for off, ha, hc in cols:
            box(mesh, mat, run.P[i] + nn * off, t, nn, ha, hc, run.g[i] - 1.0, bot[i] + 0.05)
    for end, inward in ((0, 1.0), (len(P) - 1, -1.0)):
        g = run.g[end]
        if not alone[end] or not np.isfinite(g) or not (0.3 < bot[end] - g < 8.0):
            continue
        t = run.d[end] * inward
        nn = np.array([-t[1], t[0]])
        c = run.P[end] + t * ABUT_ALONG / 2
        hc = run.hw[end]
        if below is not None and below.hits(_rect_samples(c, t, nn, ABUT_ALONG / 2, hc), g - 1.0, bot[end]).any():
            continue
        box(mesh, mat, c, t, nn, ABUT_ALONG / 2, hc, g - 1.0, bot[end] + 0.05)
    return len(piers)


REACH_MAX = 16.0         # m a mapped bridge is carried on at most until the ground is up again
REACH_DEEP = 2.5         # m the ground lies below the road beyond the mapped end of its bridge


def reach_ground(ways, dem, log=print) -> int:
    """Bridges mapped too short: the street went on beyond the end of its bridge while the ground still lay metres
    below, so its embankment filled the cutting and the tracks in it climbed over the bank to the underside of the
    bridge. The shared point of bridge and street moves on to where the ground is up."""
    use = {}
    key = lambda p: tuple(np.round(np.asarray(p, float), 1))
    drive = [w for w in ways if w.tags.get("highway") in R.ROAD_CLASSES and len(w.pts) > 1]
    for w in drive:
        for p in {key(p) for p in w.pts}:
            use.setdefault(p, []).append(w)
    carried = lambda w: any(w.tags.get(k) not in (None, "no") for k in ("bridge", "tunnel"))
    n = 0
    for b in drive:
        if b.tags.get("bridge") in (None, "no") or b.tags.get("tunnel") not in (None, "no"):
            continue
        for end in (0, -1):
            node = key(b.pts[end])
            mates = [w for w in use.get(node, ()) if w is not b]
            if len(mates) != 1 or carried(mates[0]):
                continue
            g = mates[0]
            first = key(g.pts[0]) == node
            if first == (key(g.pts[-1]) == node):       # (in the middle of it, or a ring)
                continue
            q = np.asarray(g.pts if first else g.pts[::-1], float)
            s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
            if s[-1] < 6.0:
                continue
            # up to the next junction, and enough of the street stays
            stop = next((s[i] for i in range(1, len(q) - 1) if len(use.get(key(q[i]), ())) > 1), s[-1])
            stop = min(REACH_MAX, stop - 1.0, s[-1] - 4.0)
            t = np.arange(0.0, min(s[-1], 32.0), 0.5)
            at = lambda v: np.array([np.interp(v, s, q[:, 0]), np.interp(v, s, q[:, 1])])
            z = np.array([_num_or_nan(dem.sample(*at(v))) for v in t])
            top = z[t >= min(10.0, s[-1] / 2)]
            if stop < 0.5 or not np.isfinite(top).any():
                continue
            top = float(np.nanmedian(top))
            deep = np.flatnonzero(z < top - REACH_DEEP)
            if not len(deep) or t[deep[0]] > 3.0:
                continue
            up = np.flatnonzero((t > t[deep[0]]) & (z > top - 1.0))
            if not len(up) or t[up[0]] > REACH_MAX:     # (it never comes up: a slope, not the end of a bridge)
                continue
            v = min(float(t[up[0]]) + 0.5, stop)
            m = at(v)
            on = q[(s > 0.0) & (s < v - 0.05)]
            rest = np.vstack([m[None], q[s > v + 0.05]])
            g.pts = rest if first else rest[::-1]
            own = np.asarray(b.pts, float)
            b.pts = np.vstack([own, on, m[None]]) if end == -1 else np.vstack([m[None], on[::-1], own])
            use.pop(node, None)
            use[key(m)] = [b, g]
            n += 1
    if n:
        log(f"Bridges: {n} ends carried on to where the ground is up again")
    return n


def _num_or_nan(v):
    return float(v) if v is not None and np.isfinite(v) else np.nan
