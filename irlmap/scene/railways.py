"""Railways from OSM in ballast: bed with sleepers (texture) and two steel rails per track. How high every track
lies and which ones lie in ballast at all comes from tracks.py (one network); rails in streets (trams, old
sidings) are built by tram.py. Raised tracks stand on concrete: solid while low, slab with piers above that,
one slab for tracks side by side. In level crossings the rails lie in the road surface. Tunnels are left out."""

from __future__ import annotations

import numpy as np
from PIL import Image

from .. import textures as tex
from ..mesh import Mesh
from . import roads as R
from . import tracks
from .signage import _face

KINDS = {"rail": 1.435, "light_rail": 1.435, "narrow_gauge": 1.0, "tram": 1.0}
BALLAST_TOP = 2.9         # width of the bed's top (sleepers 2.6 m)
BALLAST_H = 0.22          # top above the ground at the centre
FOOT = 0.75               # horizontal run of each slope
RAIL_W = 0.07
RAIL_H = 0.16             # above the ballast top (sleeper + rail)
STEP = 2.0                # resampling before simplification
SIMPLIFY = 0.03           # Douglas-Peucker tolerance (m): straight track = few long segments
TILE_U = 1.2              # ballast texture repeat along the track (two sleepers)
ON_ROAD = 1.0             # a road surface within this of the track ground counts as level crossing
FLUSH_STEP = 1.0          # m: tram rails are sampled this often (they follow the drawn street surface)


def ballast_texture(size=256) -> Image.Image:
    """u along the track (two sleepers per repeat), v across the bed (BALLAST_TOP)."""
    n = tex.fbm(size, 48, 4, 71)
    fine = tex.fbm(size, 128, 2, 72)
    stone = np.array([0.40, 0.37, 0.34])[None, None, :] * (0.72 + 0.45 * n[..., None] + 0.25 * (fine[..., None] - 0.5))
    img = stone.copy()
    u = (np.arange(size) + 0.5) / size * TILE_U          # metres along
    v = (np.arange(size) + 0.5) / size * BALLAST_TOP      # metres across
    sleeper_u = np.zeros(size, bool)
    for c in (0.3, 0.9):
        sleeper_u |= np.abs(u - c) < 0.13
    sleeper_v = np.abs(v - BALLAST_TOP / 2) < 1.3
    m = sleeper_v[:, None] & sleeper_u[None, :]
    concrete = np.array([0.52, 0.51, 0.48])[None, :] * (0.9 + 0.2 * fine[m][:, None])
    img[m] = concrete
    return tex.rgb(np.clip(img, 0, 1))


def _tracks(ways, trams=False):
    """Ground-level tracks; trams only with trams=True (they are built by scene/tram.py)."""
    for w in ways:
        t = w.tags
        kind = t.get("railway")
        if kind not in KINDS or len(w.pts) < 2 or (kind == "tram" and not trams):
            continue
        if t.get("bridge") not in (None, "no") or t.get("tunnel") not in (None, "no") or t.get("covered") == "yes":
            continue
        gauge = KINDS[kind]
        g = t.get("gauge", "")
        if g.isdigit():
            gauge = int(g) / 1000.0
        yield kind, gauge, w.pts


def tram_strip():
    from .tram import strip_texture
    return strip_texture()


def bridge_lines(ways):
    """Polylines of all tracks on bridges (roads pass under them, see roads.level_under_bridges)."""
    return [np.asarray(w.pts, float) for w in ways if w.tags.get("railway") in KINDS and len(w.pts) > 1
            and w.tags.get("bridge") not in (None, "no") and w.tags.get("tunnel") in (None, "no")]


def heavy_lines(ways):
    """Polylines of ground-level tracks in ballast: no trams, no sidings in streets (see paved)."""
    return [np.asarray(w.pts, float) for w in ways if tracks.usable(w) and not tracks.on_bridge(w) and not tracks.in_street(w)]


SHELF = 1.6         # m either side of a track centre that must be level ground
SHIFT_MAX = 4.5


def settle_tracks(ways, dem, log=print) -> int:
    """Main-line tracks whose mapped line runs along the edge of a bank (the mapping is 2-3 m off there:
    in a test town the line lay on the road 7 m above the railway) are moved sideways onto the level ground
    beside it, neighbouring tracks by the same amount. Changes the ways' points; returns samples moved."""
    P, D = [], []
    mine = [w for w in ways if w.tags.get("railway") in KINDS and w.tags["railway"] != "tram" and len(w.pts) > 1]
    offs = np.r_[0.0, [s * o for o in np.arange(0.5, SHIFT_MAX + 0.1, 0.5) for s in (1, -1)]]
    prof = np.arange(-SHELF, SHELF + 0.01, 0.4)
    for w in mine:
        if w.tags.get("bridge") not in (None, "no") or w.tags.get("tunnel") not in (None, "no"):
            continue
        p = R.resample(np.asarray(w.pts, float), 4.0)
        if len(p) < 4:
            continue
        d = np.gradient(p, axis=0)
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        left = np.column_stack([-d[:, 1], d[:, 0]])
        o = offs[:, None] + prof[None, :]
        q = p[:, None, None, :] + left[:, None, None, :] * o[None, ..., None]
        z = np.asarray(dem.sample(q[..., 0].ravel(), q[..., 1].ravel()), float).reshape(q.shape[:-1])
        span, mid = np.ptp(z, axis=2), np.median(z, axis=2)
        edge = span[:, 0] > 1.2
        mv = np.zeros(len(p))
        for i in np.flatnonzero(edge):
            ok = np.flatnonzero((span[i] < 0.5) & (mid[i] < z[i, 0].max() - 0.8))      # the lower side
            if len(ok):
                mv[i] = offs[ok[0]]
        k = np.flatnonzero(mv)
        # (a stretch, not a single culvert or a stray sample)
        run = [k_ for k_ in k if ((np.abs(k - k_) <= 5) & (np.sign(mv[k]) == np.sign(mv[k_]))).sum() >= 4]
        for i in run:
            near = [j for j in run if abs(j - i) <= 4 and np.sign(mv[j]) == np.sign(mv[i])]
            v = max((mv[j] for j in near), key=abs)
            P.append(p[i])
            D.append(left[i] * v)
    if not P:
        return 0
    P, D = np.array(P), np.array(D)
    for w in mine:
        q = np.asarray(w.pts, float)
        if np.hypot(*(q[:, None] - P[None]).transpose(2, 0, 1)).min() > 80 and len(q) < 2:
            continue
        lo, hi = q.min(axis=0) - 40, q.max(axis=0) + 40
        if not ((P >= lo) & (P <= hi)).all(axis=1).any():
            continue
        q = R.resample(q, 4.0)
        dist = np.hypot(*(q[:, None] - P[None]).transpose(2, 0, 1))
        g = np.exp(-(dist / 8.0) ** 2) + 1e-30
        v = (g[..., None] * D[None]).sum(axis=1) / g.sum(axis=1, keepdims=True)
        fade = np.clip(1.0 - (dist.min(axis=1) - 8.0) / 30.0, 0.0, 1.0)
        fade = fade * fade * (3 - 2 * fade)
        if fade.max() > 0:
            w.pts = q + v * fade[:, None]
    log(f"Railways: {len(P)} track points moved off the edge of a bank")
    return len(P)


TRACK_BAND = BALLAST_TOP / 2 + FOOT + 0.6   # m beside a track centre that belongs to its formation
TRACK_LIFT = 0.4                            # terrain this far above the measured formation is wrong there


def level_tracks(tiles, ways, dem, roads, log=print) -> int:
    """The ground under main-line tracks is the measured terrain again where a road beside it had pulled it
    up (a road 6 m above the line in a test town: the track lay on a 7 m wall of ballast at road level). Not
    inside a carriageway. Before the paving: its edge walls then stand between road and track. Returns
    the vertices lowered."""
    from ..geo import TILE
    segs = [(p[:-1], p[1:]) for p in (R.resample(q, 4.0) for q in heavy_lines(ways)) if len(p) > 1]
    if not segs:
        return 0
    A, B = np.concatenate([s[0] for s in segs]), np.concatenate([s[1] for s in segs])
    lo_s, hi_s = np.minimum(A, B) - TRACK_BAND, np.maximum(A, B) + TRACK_BAND
    built = [(oj, si) for oj, o in enumerate(roads) if o.z is not None and not o.tunnel for si in range(len(o.pts) - 1)
             if o.keep is None or o.keep[si] or o.keep[si + 1]]
    ra = np.array([roads[o].pts[s] for o, s in built]).reshape(-1, 2)
    moved = 0
    for t in tiles:
        x0, y0 = t.i * TILE, t.j * TILE
        near = np.flatnonzero((hi_s[:, 0] >= x0) & (lo_s[:, 0] <= x0 + TILE) & (hi_s[:, 1] >= y0) & (lo_s[:, 1] <= y0 + TILE))
        if not len(near):
            continue
        P = t.positions
        d = np.full(len(P), np.inf)
        for k in near:
            m = np.flatnonzero((P[:, :2] >= lo_s[k]).all(axis=1) & (P[:, :2] <= hi_s[k]).all(axis=1))
            if len(m):
                d[m] = np.minimum(d[m], R._project(P[m, :2], A[k], B[k])[1])
        m = np.flatnonzero(d < TRACK_BAND)
        if not len(m):
            continue
        z = np.asarray(dem.sample(P[m, 0], P[m, 1]), float)
        m = m[np.isfinite(z) & (P[m, 2] > z + TRACK_LIFT)]
        if not len(m):
            continue
        c = np.flatnonzero((np.abs(ra - [x0 + TILE / 2, y0 + TILE / 2]) < TILE / 2 + 20).all(axis=1)) if len(ra) else []
        if len(c):
            m = m[~R.within_carriageway(roads, [built[k] for k in c], P[m, :2], 0.5)]
        P[m, 2] = dem.sample(P[m, 0], P[m, 1])
        moved += len(m)
    if moved:
        log(f"Railways: {moved} ground points under tracks back at their measured height")
    return moved


CUT_FROM = 0.5       # m the ground must lie over the rails to be cut away
CUT_HALF = 2.6       # m beside the track centre: the floor of the cutting
CUT_REACH = 5.2      # ... to where its banks go
CUT_BANK = 1.8       # m up per metre out
CUT_THIN = (6.0, 7.5, 9.0)   # m beside the track: ground down at its level there = no bank left between (a row of teeth)


def cut_banks(tiles, net, roads, log=print, ground=None) -> int:
    """No track runs through a bank: a line comes down from a bridge at a railway's grade while the ground drops at
    once, so the rails vanished in the ground for 60 m. The ground over them becomes a cutting. Not inside a
    carriageway. Returns the vertices lowered."""
    from ..geo import TILE
    P, H, F = [], [], []
    for w, q, s, h, g in net:
        if tracks.on_bridge(w) or not (g > h + CUT_FROM - 0.2).any():
            continue
        p, hp = net.fine(q, s, h, 1.0)
        gp = net.fine(q, s, g, 1.0)[1]
        m = gp > hp + CUT_FROM
        m[1:-1] |= m[:-2] | m[2:]
        P.append(p[m])
        H.append(hp[m] - tracks.RAIL_ABOVE)
        left = tracks._left(p)[m]
        reach = np.full((int(m.sum()), 2), CUT_REACH)       # (left, right: how far the ground is level with the track)
        for e, sd in enumerate((1.0, -1.0)):
            for far in reversed(CUT_THIN if ground is not None else ()):
                z = np.array([tracks._num(ground(*x)) for x in P[-1] + sd * far * left])
                reach[z < H[-1] + 0.5, e] = far
        F.append(np.column_stack([left, reach]))
    if not P or not len(P := np.concatenate(P)):
        return 0
    H, F = np.concatenate(H), np.concatenate(F)
    far = CUT_THIN[-1]
    built = [(oj, si) for oj, o in enumerate(roads) if o.z is not None and not o.tunnel for si in range(len(o.pts) - 1)
             if o.keep is None or o.keep[si] or o.keep[si + 1]]
    ra = np.array([roads[o].pts[s] for o, s in built]).reshape(-1, 2)
    moved = 0
    for t in tiles:
        mid = np.array([t.i + 0.5, t.j + 0.5]) * TILE
        k = np.flatnonzero((np.abs(P - mid) < TILE / 2 + far).all(axis=1))
        if not len(k):
            continue
        V = t.positions
        m = np.flatnonzero((V[:, :2] > P[k].min(axis=0) - far).all(axis=1) & (V[:, :2] < P[k].max(axis=0) + far).all(axis=1))
        if not len(m):
            continue
        top = np.full(len(m), np.inf)
        for i in k:
            r = V[m, :2] - P[i]
            d = np.hypot(*r.T)
            to = np.where(r @ F[i, :2] > 0, F[i, 2], F[i, 3])
            on = d < to
            bank = np.where(to > CUT_REACH, 0.0, CUT_BANK)
            top[on] = np.minimum(top[on], H[i] + (bank * np.maximum(d - CUT_HALF, 0.0))[on])
        lower = V[m, 2] > top + 0.01
        m, top = m[lower], top[lower]
        near = np.flatnonzero((np.abs(ra - mid) < TILE / 2 + 20).all(axis=1)) if len(ra) else []
        if len(near) and len(m):
            free = ~R.within_carriageway(roads, [built[c] for c in near], V[m, :2], 0.8)
            m, top = m[free], top[free]
        V[m, 2] = top
        moved += len(m)
    if moved:
        log(f"Railways: {moved} ground points over tracks cut away")
    return moved


def build(ways, roads, index, ground, log=print, pave=None, deck=None, viaducts=None, net=None) -> Mesh:
    """Main-line, yard and siding tracks in ballast (rails in streets: scene/tram.py). net: tracks.Network with
    the height of every track (made here from pave = DrawnSurface of the paving and deck(x, y) = the surface
    model if not given). viaducts: a Mesh the raised tracks go into (kept apart from what is cleared under the
    main roads), else the result."""
    from .signage import _drawn
    mesh = Mesh()
    vmesh = mesh if viaducts is None else viaducts
    drawn = _drawn(roads, index) if roads else None
    surf = tracks.Surfaces(drawn, pave)
    net = net if net is not None else tracks.Network(ways, ground, surf, deck)
    lines = []
    for w, q, s, H, _ in net:
        if tracks.in_street(w):
            continue
        p, h = net.fine(q, s, H, STEP)
        lines.append(_Track(p, h, np.array([tracks._num(ground(*x)) for x in p]), tracks.gauge_of(w)))
    for t in lines:
        t.cross(surf)
    _neighbours(lines)
    from . import bridges as B
    from . import validate as V
    below = V.Carriageways(roads or [], inset=-B.PIER_CLEAR)
    cw = V.Carriageways(roads or [])
    rails = B.RailIndex(B.rail_lines(ways))
    total = flush = 0.0
    piers, raised = _raised(vmesh, lines, ground, below, rails, cw)
    for t in lines:
        flush += _open(mesh, t, surf, ground)
        total += t.s[-1]
    log(f"Railways: {len(lines)} tracks, {total / 1000:.1f} km ({flush / 1000:.1f} km flush in level crossings and on "
        f"road decks, {raised / 1000:.1f} km raised on {piers} piers)")
    return mesh


EASE = 12.0              # m over which rails come down to the surface of a crossing
RAISED = 1.0             # m of rail bed over the ground from which it stands on a structure
SOLID = 3.4              # m: lower structures are solid down to the ground
SLAB_HALF = 2.5          # m slab edge beside the outermost track
MERGE = 0.9              # m: closer than this to another track (a switch) only one of them has a ballast bed


class _Track:
    """One track: points p, rail head h, ground g; flush: rails lie in a drivable surface there."""

    def __init__(self, p, h, g, gauge):
        self.p, self.h, self.gauge = p, np.asarray(h, float).copy(), gauge
        self.g = np.where(np.isfinite(g), g, self.h - tracks.RAIL_ABOVE)
        self.left = tracks._left(p)
        self.s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        n = len(p)
        self.flush, self.up = np.zeros(n, bool), np.zeros(n, bool)
        self.half = {1.0: np.full(n, SLAB_HALF), -1.0: np.full(n, SLAB_HALF)}
        self.second = np.zeros(n, bool)      # another track has the ballast here (a switch)
        self.skip = np.zeros(n, bool)

    def cross(self, surf):
        """Where a drivable surface lies under both rails: rails flush in it, the line eased onto it."""
        z = [surf.height(self.p + self.left * sd * self.gauge / 2, self.h) for sd in (-1.0, 1.0)]
        ok = np.isfinite(z[0]) & np.isfinite(z[1])
        m = np.where(ok, (np.nan_to_num(z[0]) + np.nan_to_num(z[1])) / 2, np.nan)
        on = ok & (np.abs(np.nan_to_num(m, nan=1e6) - self.h) < 0.8)
        on[1:-1] |= on[:-2] & on[2:] & ok[1:-1]
        self.flush = on
        if on.any():
            k = np.flatnonzero(on)
            near = k[np.abs(self.s[:, None] - self.s[k][None, :]).argmin(axis=1)]
            f = np.clip(1.0 - np.abs(self.s - self.s[near]) / EASE, 0.0, 1.0)
            f = f * f * (3 - 2 * f)
            self.h = self.h + f * (m[near] + 0.03 - self.h[near])
        self.up = ~on & (self.h - tracks.RAIL_ABOVE - self.g > RAISED)
        self.up[1:-1] |= self.up[:-2] & self.up[2:] & ~on[1:-1]
        self.up[1:-1] &= self.up[:-2] | self.up[2:]


def _neighbours(lines):
    """Raised tracks side by side share one slab: each reaches to the middle between the two, parapets only
    outside. At a switch one track keeps its ballast, the other lies in it."""
    if not lines:
        return
    P = np.concatenate([t.p for t in lines])
    own = np.concatenate([np.full(len(t.p), k) for k, t in enumerate(lines)])
    at = np.concatenate([np.arange(len(t.p)) for t in lines])
    H = np.concatenate([t.h for t in lines])
    up = np.concatenate([t.up for t in lines])
    flush = np.concatenate([t.flush for t in lines])
    left = np.concatenate([t.left for t in lines])
    cell = 8.0
    cells = {}
    for k, key in enumerate(map(tuple, np.floor(P / cell).astype(int))):
        cells.setdefault(key, []).append(k)
    for (cx, cy), mine in cells.items():
        js = np.array([j for a in (-1, 0, 1) for b in (-1, 0, 1) for j in cells.get((cx + a, cy + b), ())])
        for i in mine:
            rel = P[js] - P[i]
            lat = rel @ left[i]
            along = rel[:, 0] * left[i][1] - rel[:, 1] * left[i][0]
            ok = (own[js] != own[i]) & (np.abs(along) < STEP * 0.6) & (np.abs(H[js] - H[i]) < 1.2)
            t, k = lines[own[i]], at[i]
            c = ok & (np.abs(lat) < MERGE) & ~flush[js]
            if c.any() and own[js[c]].min() < own[i]:
                t.second[k] = True
            if not up[i]:
                continue
            ok &= up[js]
            if (ok & (np.abs(lat) < 0.15) & (own[js] < own[i])).any():
                t.skip[k] = True
            for side in (1.0, -1.0):
                m = ok & (lat * side > 0.15) & (np.abs(lat) < CORRIDOR)
                if m.any():
                    t.half[side][k] = np.abs(lat[m]).min() / 2 + 0.01


def _raised(mesh, lines, ground, below, rails, cw):
    """Structure, ballast and rails of the raised stretches: slabs side by side are one body (scene/decks.py).
    -> (piers, metres)."""
    from . import bridges as B
    from . import decks as D
    n_piers, metres, strips = 0, 0.0, []
    for t in lines:
        if t.up.sum() < 2:
            continue
        slab = t.h - RAIL_H - BALLAST_H
        seg = t.up[:-1] & t.up[1:]
        skip = t.skip[:-1] & t.skip[1:]
        hl, hr = t.half[1.0], t.half[-1.0]
        keep = seg & (skip | B.clear_of_lanes(t.p, slab, hl, hr, cw))
        strips.append(D.Strip(t.p, slab, hl, hr, kind="rail", style=("concrete", "concrete"), seg=keep & ~skip))
        for run in R._runs(keep):
            k = slice(run.start, run.stop + 1)
            n_piers += B.supports(mesh, t.p[k], slab[k], (hl[k], hr[k]), ground, below, rails, alone=~t.skip[k])
        metres += float(np.diff(t.s)[keep].sum())
        _bed(mesh, t, keep & ~(t.second[:-1] & t.second[1:]), t.h - RAIL_H,
             {sd: (t.p + t.left * sd * (BALLAST_TOP / 2 + 0.35), t.h - RAIL_H - BALLAST_H + 0.01) for sd in (1.0, -1.0)})
        _rail_pair(mesh, t, np.flatnonzero(keep))
    if strips:
        F = D.Field(strips)
        D.fill(F, mesh, mat="irl_concrete", cover=False)
        lane, line = D.level_test([cw]), _runs_on(lines)
        D.shell(F, mesh, lambda q, z: lane(q, z) | line(q, z), lambda q: B._ground_of(ground, q), over=D.lane_below(cw), railing=False,
                keep_off=rails)
    return n_piers, metres


def _runs_on(lines, reach=2.2, tol=0.6):
    """goes_on for decks.shell: a track lies there at the level of the slab (the parapet of a raised stretch ran
    across the rails where it comes down to the ground)."""
    P = np.concatenate([t.p for t in lines])
    H = np.concatenate([t.h for t in lines]) - RAIL_H - BALLAST_H
    cells = {}
    for k, key in enumerate(map(tuple, np.floor(P / 4.0).astype(int))):
        cells.setdefault(key, []).append(k)

    def test(Q, z):
        out = np.zeros(len(Q), bool)
        for i, (cx, cy) in enumerate(np.floor(np.asarray(Q) / 4.0).astype(int)):
            js = [j for a in (-1, 0, 1) for b in (-1, 0, 1) for j in cells.get((cx + a, cy + b), ())]
            if js:
                out[i] = bool(((np.hypot(*(P[js] - Q[i]).T) < reach) & (np.abs(H[js] - z[i]) < tol)).any())
        return out
    return test


def _open(mesh, t, surf, ground):
    """Ballast on the ground and rails; in crossings the rails lie in the road surface. -> metres flush."""
    from .tram import _embed
    n = len(t.p)
    up = t.up[:-1] & t.up[1:]
    flush = t.flush[:-1] & t.flush[1:]
    open_ = ~up & ~flush
    top = t.h - RAIL_H
    feet = {}
    for sd in (1.0, -1.0):
        fp = t.p + t.left * sd * (BALLAST_TOP / 2 + FOOT)
        fz = np.array([tracks._num(ground(*p)) for p in fp])
        # (a bank beside the track: the bed ends in it. It once followed the ground up a wall)
        feet[sd] = (fp, np.clip(np.where(np.isfinite(fz), fz, t.g) - 0.08, top - 1.4, top - 0.05))
    if open_.any():
        change = t.flush | t.up | t.second
        idx = _simplify_idx(t.p, t.h, change)
        idx = np.unique(np.r_[idx, np.flatnonzero(np.diff(open_.astype(int))) + 1])
        sub = _Sub(t, idx, feet)
        sg = np.array([open_[a] for a in idx[:-1]], bool)
        _bed(mesh, sub, sg & ~(sub.second[:-1] & sub.second[1:]), sub.h - RAIL_H, sub.feet)
        _rail_pair(mesh, sub, np.flatnonzero(sg))
    metres = 0.0
    for run in R._runs(flush):
        k = slice(run.start, run.stop + 1)
        p = R.resample(t.p[k], 0.5)
        if len(p) < 2:
            continue
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        h = np.interp(s * (t.s[run.stop] - t.s[run.start]) / s[-1], t.s[k] - t.s[run.start], t.h[k])
        metres += _embed(mesh, p, tracks._left(p), t.gauge, surf, h, np.ones(len(p), bool))
    return metres


class _Sub:
    """The points idx of a track (straight stretches need few)."""

    def __init__(self, t, idx, feet):
        self.p, self.h, self.left, self.s, self.gauge = t.p[idx], t.h[idx], t.left[idx], t.s[idx], t.gauge
        self.second = t.second[idx]
        self.feet = {sd: (p[idx], z[idx]) for sd, (p, z) in feet.items()}


def quads(mesh, mat, a, b, c, d, want, uv):
    """Many quads a b c d ((n, 3) each) at once; want (n, 3) = the side they are seen from; uv (n, 4, 2)."""
    n = len(a)
    if not n:
        return
    P = np.stack([a, b, c, d], axis=1)
    nn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]) + np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 0])
    ln = np.linalg.norm(nn, axis=1)
    ok = ln > 1e-9
    P, nn, uv, want = P[ok], nn[ok] / ln[ok, None], np.asarray(uv, float)[ok], np.broadcast_to(want, (n, 3))[ok]
    turn = (nn * want).sum(axis=1) < 0
    P[turn], uv[turn], nn[turn] = P[turn][:, ::-1], uv[turn][:, ::-1], -nn[turn]
    part = mesh.part(mat)
    base = len(part.positions)
    part.positions += [tuple(v) for v in P.reshape(-1, 3).tolist()]
    part.normals += [tuple(v) for v in np.repeat(nn, 4, axis=0).tolist()]
    part.uvs += [tuple(v) for v in uv.reshape(-1, 2).tolist()]
    k = base + 4 * np.arange(len(P))[:, None]
    part.indices += [tuple(v) for v in np.concatenate([k + [0, 1, 2], k + [0, 2, 3]], axis=1).reshape(-1, 3).tolist()]


def _at(p, z):
    return np.column_stack([p, z])


def _uv4(u0, u1, v0, v1):
    """uv of quads (start low, end low, end high, start high): u along, v across."""
    n = len(u0)
    v0, v1 = np.full(n, float(v0)), np.full(n, float(v1))
    return np.stack([np.column_stack([u0, v0]), np.column_stack([u1, v0]), np.column_stack([u1, v1]),
                     np.column_stack([u0, v1])], axis=1)


def _bed(mesh, t, seg, top, feet):
    i = np.flatnonzero(seg)
    j = i + 1
    hb = BALLAST_TOP / 2
    l_, r_ = t.p + t.left * hb, t.p - t.left * hb
    u0, u1 = t.s[i] / TILE_U, t.s[j] / TILE_U
    quads(mesh, "rl_ballast", _at(r_[i], top[i]), _at(r_[j], top[j]), _at(l_[j], top[j]), _at(l_[i], top[i]),
          np.array([0.0, 0.0, 1.0]), _uv4(u0, u1, 1, 0))
    for sd, e in ((1.0, l_), (-1.0, r_)):
        fp, fz = feet[sd]
        quads(mesh, "rl_slope", _at(e[i], top[i]), _at(e[j], top[j]), _at(fp[j], fz[j]), _at(fp[i], fz[i]),
              np.column_stack([t.left[i] * sd, np.full(len(i), 0.6)]), _uv4(u0, u1, 0, 0.25))


def _rail_pair(mesh, t, i):
    """Two rails with their heads at t.h on the segments i."""
    j = i + 1
    n = len(i)
    hi, lo = t.h, t.h - RAIL_H + 0.02
    flat = np.broadcast_to(np.array([[0.0, 0.0], [1, 0], [1, 0.1], [0, 0.1]]), (n, 4, 2)).copy()
    for sd in (-1.0, 1.0):
        c = t.p + t.left * sd * (t.gauge / 2 + RAIL_W / 2)
        a, b = c + t.left * RAIL_W / 2, c - t.left * RAIL_W / 2
        for e, out in ((a, 1.0), (b, -1.0)):
            quads(mesh, "rl_steel", _at(e[i], lo[i]), _at(e[j], lo[j]), _at(e[j], hi[j]), _at(e[i], hi[i]),
                  np.column_stack([t.left[i] * out, np.zeros(n)]), flat)
        quads(mesh, "rl_head", _at(b[i], hi[i]), _at(b[j], hi[j]), _at(a[j], hi[j]), _at(a[i], hi[i]),
              np.array([0.0, 0.0, 1.0]), flat)


def _rails(mesh, pts, left, gauge, tops, bots, seg=None):
    """Two rails (steel sides + light head) along pts; tops / bots {side: heights}; seg: segments kept."""
    for i in range(len(pts) - 1):
        j = i + 1
        if seg is not None and not seg[i]:
            continue
        for side in (-1.0, 1.0):
            rail_top, rail_bot = tops[side], bots[side]
            off = side * (gauge / 2 + RAIL_W / 2)
            ci, cj = pts[i] + left[i] * off, pts[j] + left[j] * off
            for e in (-1.0, 1.0):
                pa, pb = ci + left[i] * e * RAIL_W / 2, cj + left[j] * e * RAIL_W / 2
                _face(mesh, "rl_steel", [(*pa, rail_bot[i]), (*pb, rail_bot[j]), (*pb, rail_top[j]), (*pa, rail_top[i])],
                      (*(left[i] * e), 0.0), [(0, 0), (1, 0), (1, 0.1), (0, 0.1)])
            ql, qr = ci + left[i] * RAIL_W / 2, ci - left[i] * RAIL_W / 2
            wl, wr = cj + left[j] * RAIL_W / 2, cj - left[j] * RAIL_W / 2
            _face(mesh, "rl_head", [(*qr, rail_top[i]), (*wr, rail_top[j]), (*wl, rail_top[j]), (*ql, rail_top[i])],
                  (0, 0, 1), [(0, 0), (1, 0), (1, 0.1), (0, 0.1)])


CORRIDOR = 7.0           # m: raised tracks this close side by side share one slab


def _simplify_idx(pts, z, road):
    """Indices kept: Douglas-Peucker in plan and height, every change of the on-road flag kept."""
    xyz = np.column_stack([pts, z])
    keep = np.zeros(len(pts), bool)
    keep[0] = keep[-1] = True
    keep[1:] |= road[1:] != road[:-1]
    keep[:-1] |= road[1:] != road[:-1]
    cuts = np.flatnonzero(keep)
    for a, b in zip(cuts[:-1], cuts[1:]):
        stack = [(a, b)]
        while stack:
            p, q = stack.pop()
            if q - p < 2:
                continue
            seg = xyz[q] - xyz[p]
            L = max(np.linalg.norm(seg), 1e-9)
            rel = xyz[p + 1:q] - xyz[p]
            t = np.clip(rel @ seg / L ** 2, 0, 1)
            dist = np.linalg.norm(rel - t[:, None] * seg, axis=1)
            k = int(np.argmax(dist))
            # segments stay under 25 m so the bed follows the ground between samples
            if dist[k] > SIMPLIFY or L > 25.0:
                keep[p + 1 + k] = True
                stack += [(p, p + 1 + k), (p + 1 + k, q)]
    return np.flatnonzero(keep)


def near_tracks(ways, xy, reach=3.0):
    """Points within reach of a railway / tram track centre line (no tree grows on the rails)."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    out = np.zeros(len(xy), bool)
    if not len(xy):
        return out
    cell = 32.0
    grid = {}
    for k, p in enumerate(np.floor(xy / cell).astype(int)):
        grid.setdefault(tuple(p), []).append(k)
    for _kind, _gauge, raw in _tracks(ways, trams=True):
        pts = np.asarray(raw, float)
        for a, b in zip(pts[:-1], pts[1:]):
            lo = np.floor((np.minimum(a, b) - reach) / cell).astype(int)
            hi = np.floor((np.maximum(a, b) + reach) / cell).astype(int)
            ids = [k for cx in range(lo[0], hi[0] + 1) for cy in range(lo[1], hi[1] + 1) for k in grid.get((cx, cy), ())]
            if not ids:
                continue
            q = xy[ids]
            t, dist, _ = R._project(q, a, b)
            out[np.asarray(ids)[dist < reach]] = True
    return out


YARD_R = 7.0        # m around main-line tracks inside surveyed railway land that become ballast ground


def _gravel(size: int, seed: int = 7) -> np.ndarray:
    """Loose ballast seen from above: grey-brown stones (float RGB 0..1, size x size)."""
    fine = tex.fbm(size, max(8, size // 6), 3, seed)
    coarse = tex.fbm(size, 6, 3, seed + 1)
    base = np.array([0.43, 0.41, 0.38])
    lum = 0.78 + 0.34 * (fine - 0.5) + 0.12 * (coarse - 0.5)
    rust = np.clip((coarse - 0.55) * 2, 0, 1)[..., None] * np.array([0.05, 0.02, -0.02])
    return np.clip(base * lum[..., None] + rust, 0, 1)


def yard_ground(ortho: dict, av_rail, lines, log=print) -> int:
    """Rail yards: between the modelled tracks the ground showed the aerial photo (painted rails and
    wagons, flat). Inside surveyed railway land (AV 'Bahn') and within YARD_R of a main-line track the
    terrain texture becomes ballast, with a soft edge. Changes the ortho tiles in place; returns tiles."""
    if not av_rail or not lines:
        return 0
    from . import paved as P
    from ..sources import imagery
    lo = np.min([ln.min(axis=0) for ln in lines], axis=0) - YARD_R
    hi = np.max([ln.max(axis=0) for ln in lines], axis=0) + YARD_R
    done = 0
    for (i, j), img in list(ortho.items()):
        if img is None or (i + 1) * P.TILE < lo[0] or i * P.TILE > hi[0] or (j + 1) * P.TILE < lo[1] or j * P.TILE > hi[1]:
            continue
        win = P._Window(i, j)
        m = P._holed_raster(win, av_rail)
        if not m.any():
            continue
        m &= P._line_raster(win, lines, YARD_R)
        if not m.any():
            continue
        m = m[P.MARGIN:P.MARGIN + P.N, P.MARGIN:P.MARGIN + P.N]
        w = img.width
        pad = int(round(w * imagery.PAD))
        mi = Image.fromarray((m * 255).astype(np.uint8)).resize((w - 2 * pad, w - 2 * pad), Image.BILINEAR)
        from PIL import ImageFilter
        mi = mi.filter(ImageFilter.GaussianBlur(max(1, w // 256)))
        mask = np.pad(np.asarray(mi).astype(np.float32) / 255, pad, mode="edge")
        a = np.asarray(img.convert("RGB")).astype(np.float32) / 255
        lum = a.mean(axis=-1)
        canopy = np.clip((0.30 - lum) / 0.10, 0, 1) * (a[..., 1] > a[..., 0] * 1.04)   # trees stay
        mask *= 1 - canopy
        g = _gravel(w, seed=(i * 73856093 ^ j * 19349663) & 0xFFFF)
        out = a * (1 - mask[..., None]) + g * mask[..., None]
        ortho[(i, j)] = Image.fromarray(np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8))
        done += 1
    if done:
        log(f"Railways: yard ground as ballast on {done} tiles")
    return done
