"""Railways from OSM: ballast bed with sleepers (texture) and two steel rails per track; tram rails
flush in the street. Zürich-West's rail yard was only the aerial photo on the ground before.

Tunnels of railways are left out (no tube for trains yet). Tracks on bridges (round B): a track whose
bridge is a road deck (trams on the Rhine bridges, the Hardbruecke) lies flush on that deck as drawn;
every other one (railway viaducts) gets its own concrete deck with ballast, parapets and piers
(bridges.viaduct), at the height of the surface model. Where a track crosses
a road at grade (level crossing) the ballast stops and only the rails run on, flush with the road.
Where a track meets a road that is NOT at its level (the road in a cut, on a ramp) nothing is drawn
there: a ballast bed lay across the road. Trams never get a ballast bed: their rails lie flush in
the street (or in the lawn of their own track), they must not change how a car drives."""

from __future__ import annotations

import numpy as np
from PIL import Image

from .. import textures as tex
from ..mesh import Mesh
from . import roads as R
from .signage import _face, surface_at

KINDS = {"rail": 1.435, "light_rail": 1.435, "narrow_gauge": 1.0, "tram": 1.0}
BALLAST_TOP = 2.9         # width of the bed's top (sleepers 2.6 m)
BALLAST_H = 0.30          # top above the ground at the centre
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
        if t.get("layer", "0") not in ("0", "") and t.get("layer", "0").lstrip("-").isdigit() and int(t["layer"]) < 0:
            continue
        gauge = KINDS[kind]
        g = t.get("gauge", "")
        if g.isdigit():
            gauge = int(g) / 1000.0
        yield kind, gauge, w.pts


REACH = 25.0             # m: a bridge way is carried on this far where its ground is cut away beside the road
REACH_LIFT = 0.8         # m the surface model stands above the ground there


def _reach_ground(ways, ground, deck):
    """The road under a bridge is wider than the mapped bridge way (footways, cut banks): right behind
    the bridge the ground track dived to the street. There the bridge is carried on along the ground
    track until the ground is up again (surface model `deck` at the bridge's own height)."""
    if deck is None:
        return ways
    import copy

    def is_ground(w):
        t = w.tags
        return t.get("bridge") in (None, "no") and t.get("tunnel") in (None, "no") and t.get("covered") != "yes"
    ways = list(ways)
    rail = [k for k, w in enumerate(ways) if w.tags.get("railway") in KINDS and w.tags.get("railway") != "tram"
            and len(w.pts) > 1]
    for k in rail:
        if is_ground(ways[k]) or ways[k].tags.get("tunnel") not in (None, "no"):
            continue
        for end in (0, -1):
            e = np.asarray(ways[k].pts[end], float)
            for m in rail:
                if m == k or not is_ground(ways[m]):
                    continue
                q = np.asarray(ways[m].pts, float)
                turned = np.linalg.norm(q[0] - e) > 0.2
                if np.linalg.norm(q[0] - e) > 0.2:
                    q = q[::-1]
                    if np.linalg.norm(q[0] - e) > 0.2:
                        continue
                p = R.resample(q, 1.0)
                p = p[:int(REACH) + 3]
                g = np.array([np.nan if v is None else float(v) for v in (ground(*x) for x in p)])
                sm = np.asarray(deck(p[:, 0], p[:, 1]), float)
                up = sm - g < REACH_LIFT
                stop = next((i for i in range(len(p) - 1) if up[i] and up[i + 1]), None)
                # (the deck's own height all the way: no train, no tree in the surface model)
                if not stop or stop > REACH or np.abs(sm[:stop + 1] - np.median(sm[:stop + 1])).max() > 0.8:
                    continue
                s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
                at = np.linalg.norm(np.diff(p[:stop + 1], axis=0), axis=1).sum()
                if at > s[-1] - 1.0:
                    continue
                b, w = copy.copy(ways[k]), copy.copy(ways[m])
                bp = np.asarray(b.pts, float)
                add = np.vstack([q[(s > 0.01) & (s < at - 0.01)], p[stop:stop + 1]])
                b.pts = np.vstack([add[::-1], bp]) if end == 0 else np.vstack([bp, add])
                w.pts = np.vstack([p[stop:stop + 1], q[s > at + 0.01]])[::-1 if turned else 1]
                ways[k], ways[m] = b, w
                break
    return ways


def _bridge_tracks(ways):
    """Tracks on bridges (not covered, not in tunnels): (kind, gauge, points)."""
    for w in ways:
        t = w.tags
        kind = t.get("railway")
        if kind not in KINDS or kind == "tram" or len(w.pts) < 2 or t.get("bridge") in (None, "no"):
            continue
        if t.get("tunnel") not in (None, "no") or t.get("covered") == "yes":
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
    """Polylines of ground-level tracks that are not trams (their beds stay ballast, see paved)."""
    return [np.asarray(pts, float) for kind, _, pts in _tracks(ways) if kind != "tram"]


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


def build(ways, roads, index, ground, log=print, pave=None, deck=None, viaducts=None) -> Mesh:
    """pave(xy) -> lowest paving height (inf where none): flush tram rails lie on the paving.
    deck(x, y): the surface model (swissSURFACE3D), heights of railway viaducts. viaducts: a Mesh
    the viaducts go into (kept apart from what is cleared under the main roads), else the result."""
    ways = _reach_ground(ways, ground, deck)
    mesh = Mesh()
    total = flush = 0.0
    n = 0
    from .signage import _drawn
    drawn = _drawn(roads, index) if roads else None
    pieces = []
    for kind, gauge, raw in _tracks(ways):
        pts = R.resample(raw, FLUSH_STEP if kind == "tram" else STEP)
        if len(pts) < 2:
            continue
        g = np.array([ground(*p) for p in pts], dtype=object)
        ok = np.array([v is not None for v in g])
        # only where there is ground (the map): the last height used to be carried on, and tracks ran
        # up to 1.8 km beyond the edge in the air
        cuts = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
        for a, b in zip(cuts[::2], cuts[1::2]):
            if b - a >= 2:
                pieces.append((kind, gauge, pts[a:b], np.array([float(v) for v in g[a:b]])))
    for kind, gauge, pts, zg in pieces:
        zs, _ = surface_at(roads, index, pts)
        on_carriageway = np.isfinite(zs)
        if not on_carriageway.all():   # (also just beside it: the bed is 2.9 m + slopes wide)
            for off in (BALLAST_TOP / 2 + FOOT, -(BALLAST_TOP / 2 + FOOT)):
                d = np.gradient(pts, axis=0)
                d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
                side, _ = surface_at(roads, index, pts + np.column_stack([-d[:, 1], d[:, 0]]) * off)
                on_carriageway |= np.isfinite(side) & (np.abs(side - zg) > ON_ROAD)
        road = np.isfinite(zs) & (np.abs(zs - zg) < ON_ROAD)
        foreign = on_carriageway & ~road          # a road at another level: leave the track out there
        # track height: smoothed ground (sigma 6 samples = 12 m), on roads the road itself
        zt = R.smooth_1d(zg, 6.0)
        zt = np.where(road, zs, np.maximum(zt, zg - 0.15))
        # simplify the plan view only where nothing changes along the way (flush rails: never, they
        # follow the drawn street surface point by point)
        keep_idx = np.arange(len(pts)) if kind == "tram" else _simplify_idx(pts, zt, road | foreign)
        pts, zt, road, zg, foreign = pts[keep_idx], zt[keep_idx], road[keep_idx], zg[keep_idx], foreign[keep_idx]
        tram = kind == "tram"
        d = np.gradient(pts, axis=0)
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        left = np.column_stack([-d[:, 1], d[:, 0]])
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        total += s[-1]
        n += 1
        top = zt + BALLAST_H
        half = BALLAST_TOP / 2
        feet = {}
        for side in (-1.0, 1.0):
            fp = pts + left * side * (half + FOOT)
            fz = []
            for k, p in enumerate(fp):
                v = ground(*p)
                fz.append((float(v) if v is not None else zg[k]) - 0.08)
            feet[side] = (fp, np.array(fz))
        flat = road | tram                        # rails flush, no bed
        base = np.where(road, zt, zg)
        if pave is not None and tram:
            zp = pave(pts)
            on_pave = ~road & np.isfinite(zp) & (np.abs(zp - zg) < 0.5)
            base = np.where(on_pave, zp, base)
        rail_tops, rail_bots = {}, {}
        for side in (-1.0, 1.0):
            sb = base
            if flat.any() and drawn is not None:
                # each rail on the surface as drawn at its own offset (camber, cross slope, paving):
                # the centre-line height floated the rails up to 21 cm or buried them
                rp = pts + left * side * (gauge / 2 + RAIL_W / 2)
                zd = drawn.height(rp, near=base)
                if pave is not None:
                    zp2 = pave(rp)
                    zd = np.where(np.isnan(zd) & np.isfinite(zp2) & (np.abs(zp2 - base) < 0.5), zp2, zd)
                sb = np.where(flat & np.isfinite(zd) & (np.abs(zd - base) < 0.6), zd, base)
            rail_tops[side] = np.where(flat, sb + 0.006, top + RAIL_H)
            rail_bots[side] = np.where(flat, sb - 0.01, top + 0.02)
        for i in range(len(pts) - 1):
            j = i + 1
            if foreign[i] or foreign[j]:
                continue
            if flat[i] or flat[j]:
                flush += s[j] - s[i]
            else:
                a_l, a_r = pts[i] + left[i] * half, pts[i] - left[i] * half
                b_l, b_r = pts[j] + left[j] * half, pts[j] - left[j] * half
                u0, u1 = s[i] / TILE_U, s[j] / TILE_U
                _face(mesh, "rl_ballast", [(*a_r, top[i]), (*b_r, top[j]), (*b_l, top[j]), (*a_l, top[i])],
                      (0, 0, 1), [(u0, 1), (u1, 1), (u1, 0), (u0, 0)])
                for side, (ea, eb) in ((1.0, (a_l, b_l)), (-1.0, (a_r, b_r))):
                    fp, fz = feet[side]
                    out = (*(left[i] * side), 0.6)
                    _face(mesh, "rl_slope", [(*ea, top[i]), (*eb, top[j]), (*fp[j], fz[j]), (*fp[i], fz[i])], out,
                          [(u0, 0), (u1, 0), (u1, 0.25), (u0, 0.25)])
            for side in (-1.0, 1.0):
                rail_top, rail_bot = rail_tops[side], rail_bots[side]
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
    on_decks, via_m, n_piers = _on_bridges(mesh, ways, roads, ground, drawn, deck,
                                           viaducts if viaducts is not None else mesh)
    log(f"Railways: {n} tracks, {total / 1000:.1f} km ({flush / 1000:.1f} km flush in streets / level crossings)"
        + (f"; on bridges: {on_decks / 1000:.1f} km on road decks, {via_m / 1000:.1f} km of viaduct with "
           f"{n_piers} piers" if on_decks or via_m else ""))
    return mesh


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


ON_DECK = 0.6            # share of a bridge track's points over a drawn road deck: it runs on that deck
VIADUCT_HALF = 2.5       # slab edge beyond the outermost track centre (parapet >= 1.5 m from its outer rail)
VIADUCT_STEP = 2.0
VIADUCT_WAVE = 160.0     # m: shortest height wave of a viaduct (long vertical curves)


def _viaduct_heights(pts, zg, deck, ground_end):
    """Ballast top along a viaduct: the surface model where it stands clearly above the terrain
    (median across, outliers dropped), the ground track's height at both ends, smoothed."""
    n = len(pts)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    w = np.full(n, 1e-6)
    d = np.interp(s, [0.0, s[-1]], ground_end)
    if deck is not None:
        dd = np.gradient(pts, axis=0)
        dd /= np.maximum(np.linalg.norm(dd, axis=1, keepdims=True), 1e-9)
        left = np.column_stack([-dd[:, 1], dd[:, 0]])
        P3 = np.stack([pts + left * o for o in (-1.0, 0.0, 1.0)], axis=1)
        sm = np.asarray(deck(P3[..., 0], P3[..., 1]), float)
        top = np.nanmedian(sm, axis=1)
        flat = (np.nanmax(sm, axis=1) - np.nanmin(sm, axis=1)) < 0.6
        lift = top - zg
        ok = np.isfinite(top) & flat & (lift > 1.5) & (lift < 45.0)
        k = np.flatnonzero(ok)
        if len(k) >= 2:
            med = np.array([np.median(top[k[max(0, i - 2):i + 3]]) for i in range(len(k))])
            good = k[np.abs(top[k] - med) < 0.6]
            if len(good) >= 2:
                d = np.interp(s, np.r_[0.0, s[good], s[-1]], np.r_[ground_end[0], top[good], ground_end[1]])
                w[good] = 1.0
    w[[0, -1]] = 1.0
    d[[0, -1]] = ground_end
    lam = (VIADUCT_WAVE / VIADUCT_STEP / (2 * np.pi)) ** 4
    return R.whittaker(d, lam, w)


def _runs_of(mask, min_len=2):
    """(start, stop) of runs of True of at least min_len points."""
    out, k, n = [], 0, len(mask)
    while k < n:
        if mask[k]:
            e = k
            while e + 1 < n and mask[e + 1]:
                e += 1
            if e - k + 1 >= min_len:
                out.append((k, e + 1))
            k = e + 1
        else:
            k += 1
    return out


def _flush_on_deck(mesh, pts, gauge, drawn, zd):
    """Rails flush on a drawn deck (each rail at its own offset, on the level of the track's own deck:
    nothing where that level is not under a rail). Returns metres laid."""
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    d = np.gradient(pts, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    left = np.column_stack([-d[:, 1], d[:, 0]])
    fin = np.isfinite(zd)
    med = np.array([np.nanmedian(zd[max(0, i - 4):i + 5]) if fin[max(0, i - 4):i + 5].any() else np.nan
                    for i in range(len(zd))])
    good = fin & (np.abs(zd - med) < 0.3)
    if good.sum() < 2:
        return 0.0
    base = np.interp(s, s[good], zd[good])
    tops, bots = {}, {}
    ok_side = good.copy()
    for side in (-1.0, 1.0):
        rp = pts + left * side * (gauge / 2 + RAIL_W / 2)
        zr = drawn.height(rp, near=base)
        okr = np.isfinite(zr) & (np.abs(zr - base) < 0.3)
        ok_side &= okr
        zr = np.where(okr, zr, base)
        tops[side], bots[side] = zr + 0.006, zr - 0.01
    seg = ok_side[:-1] & ok_side[1:]
    _rails(mesh, pts, left, gauge, tops, bots, seg=seg)
    return float(np.sum(np.diff(s)[seg]))


CORRIDOR = 7.0           # m: tracks on bridges this close side by side share one viaduct
CORRIDOR_SHARE = 0.6     # ... over at least this share of their length
VIADUCT_MIN = 8.0        # m: shorter pieces off a deck get no viaduct (deck ends)
CORRIDOR_JOIN = 20.0     # m: a track this long beside a corridor joins it there (even if it leaves it later)
TRAM_TAIL = 40.0         # m: a tram bridge piece shorter than this next to a road deck gets no viaduct


def _on_bridges(mesh, ways, roads, ground, drawn, deck=None, vmesh=None):
    """Tracks on bridges. Where a drawn road deck is under the track (a tram on a road bridge): flush
    rails on that deck, point by point (the 60 % rule of a whole way missed trams whose bridge way runs
    on past the road deck: Basel road 316). The rest gets a viaduct: ONE per rail corridor, all parallel
    tracks within CORRIDOR on one slab with parapets on its outer edges only (one slab per track stood
    17 cm apart, with a parapet through the next track, round B). Returns (m on road decks, m of
    viaduct, piers)."""
    from . import bridges as B
    from . import validate as V
    vmesh = mesh if vmesh is None else vmesh
    pieces = []
    for kind, gauge, raw in _bridge_tracks(ways):
        pts = R.resample(np.asarray(raw, float), FLUSH_STEP)
        if len(pts) < 2:
            continue
        g = np.array([ground(*p) for p in pts], dtype=object)
        ok = np.array([v is not None for v in g])
        for a, b in _runs_of(ok):
            pieces.append((kind, gauge, pts[a:b], np.array([float(v) for v in g[a:b]])))
    if not pieces:
        return 0.0, 0.0, 0
    below = V.Carriageways(roads or [], inset=-B.PIER_CLEAR)
    rails = B.RailIndex(B.rail_lines(ways))
    on_m = via_m = 0.0
    n_piers = 0
    via = []
    for kind, gauge, pts, zg in pieces:
        zd = drawn.height(pts) if drawn is not None else np.full(len(pts), np.nan)
        on = np.isfinite(zd) & (zd > zg - 0.5)
        if deck is not None and kind != "tram":
            # (a street passing UNDER the bridge is no deck: the bridge itself stands well above it. The test town's
            # tracks lay down on the street below)
            sm = np.asarray(deck(pts[:, 0], pts[:, 1]), float)
            on &= ~(np.isfinite(sm) & (sm - zd > 2.5))
        # (close single-point gaps: a sample between two ribbons of the same deck)
        on[1:-1] |= on[:-2] & on[2:]
        for a, b in _runs_of(on):
            on_m += _flush_on_deck(mesh, pts[a:b], gauge, drawn, zd[a:b])
        for a, b in _runs_of(~on):
            seg = pts[max(0, a - 1) if a else a:b]
            length = np.sum(np.linalg.norm(np.diff(seg, axis=0), axis=1)) if len(seg) >= 2 else 0.0
            if length < VIADUCT_MIN:
                continue
            # (a tram's bridge way running on past the road deck it shares: the rails end with the deck,
            # no stub of viaduct beyond it)
            if kind == "tram" and on.any() and length < TRAM_TAIL and (a > 0 and on[a - 1] or b < len(on) and on[b]):
                continue
            p2 = R.resample(pts[a:b], VIADUCT_STEP)
            s1 = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts[a:b], axis=0), axis=1))]
            s2 = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p2, axis=0), axis=1))]
            if len(p2) < 2:
                continue
            z2 = np.interp(s2, s1, zg[a:b])
            via.append((kind, gauge, p2, z2))
    # corridors: the longest track is the axis, the tracks beside it join its slab
    via.sort(key=lambda v: -len(v[2]))
    used = [False] * len(via)
    for k, (kind, gauge, A, zgA) in enumerate(via):
        if used[k]:
            continue
        used[k] = True
        zt = _viaduct_heights(A, zgA, deck, np.array([zgA[0], zgA[-1]]) + BALLAST_H)
        sA = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(A, axis=0), axis=1))]
        members = [(gauge, A, sA, np.zeros(len(A)), np.ones(len(A), bool))]
        offl, offr = np.zeros(len(A)), np.zeros(len(A))
        grown = True
        while grown:            # (a track beside a member joins too: four tracks side by side, one slab)
            grown = False
            for m, (k2, g2, M, _) in enumerate(via):
                if used[m]:
                    continue
                t_, dist, off = R._project_many(M, A[:-1], A[1:])
                kk = dist.argmin(axis=1)
                rows = np.arange(len(M))
                dd, oo, tt = dist[rows, kk], off[rows, kk], t_[rows, kk]
                sm = sA[kk] + tt * (sA[kk + 1] - sA[kk])
                at_all = np.clip(np.searchsorted(sA, sm), 0, len(A) - 1)
                reach = np.where(oo > 0, offl[at_all], offr[at_all]) + CORRIDOR
                inside = (dd < reach) & ~((kk == 0) & (tt <= 0)) & ~((kk == len(A) - 2) & (tt >= 1))
                if inside.mean() < CORRIDOR_SHARE:
                    if inside.sum() * VIADUCT_STEP < CORRIDOR_JOIN:
                        continue
                    # (a track that runs beside the corridor for a while and then leaves it: the part
                    # beside it joins the slab, the rest becomes a piece of its own)
                    for a2, b2 in _runs_of(~inside):
                        if (b2 - a2) * VIADUCT_STEP >= VIADUCT_MIN:
                            via.append((k2, g2, M[a2:b2], via[m][3][a2:b2]))
                            used.append(False)
                used[m] = True
                grown = True
                members.append((g2, M, sm, oo, inside))
                at = at_all[inside]
                np.maximum.at(offl, at, np.maximum(oo[inside], 0.0))
                np.maximum.at(offr, at, np.maximum(-oo[inside], 0.0))
        # (no notches: the widest offset within 3 points either side)
        offl = np.array([offl[max(0, i - 3):i + 4].max() for i in range(len(A))])
        offr = np.array([offr[max(0, i - 3):i + 4].max() for i in range(len(A))])
        slab = zt - BALLAST_H
        n_p, keep = B.viaduct(vmesh, A, slab, (offl + VIADUCT_HALF, offr + VIADUCT_HALF), ground, below, rails,
                              cw=V.Carriageways(roads or []))
        n_piers += n_p
        for g2, M, sm, oo, inside in members:
            zM = np.interp(sm, sA, zt)
            # (on the slab only where the axis segment there is built)
            segk = np.clip(np.searchsorted(sA, sm) - 1, 0, len(keep) - 1)
            ok = inside & keep[segk]
            d = np.gradient(M, axis=0)
            d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
            left = np.column_stack([-d[:, 1], d[:, 0]])
            s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(M, axis=0), axis=1))]
            hb = BALLAST_TOP / 2
            sl = zM - BALLAST_H
            for i in range(len(M) - 1):
                j = i + 1
                if not (ok[i] and ok[j]):
                    continue
                a_l, a_r = M[i] + left[i] * hb, M[i] - left[i] * hb
                b_l, b_r = M[j] + left[j] * hb, M[j] - left[j] * hb
                u0, u1 = s[i] / TILE_U, s[j] / TILE_U
                _face(vmesh, "rl_ballast", [(*a_r, zM[i]), (*b_r, zM[j]), (*b_l, zM[j]), (*a_l, zM[i])],
                      (0, 0, 1), [(u0, 1), (u1, 1), (u1, 0), (u0, 0)])
                for side, (ea, eb) in ((1.0, (a_l, b_l)), (-1.0, (a_r, b_r))):
                    fa, fb = ea + left[i] * side * 0.35, eb + left[j] * side * 0.35
                    _face(vmesh, "rl_slope", [(*ea, zM[i]), (*eb, zM[j]), (*fb, sl[j] + 0.01), (*fa, sl[i] + 0.01)],
                          (*(left[i] * side), 0.6), [(u0, 0), (u1, 0), (u1, 0.25), (u0, 0.25)])
            top = zM + RAIL_H
            seg = ok[:-1] & ok[1:]
            _rails(vmesh, M, left, g2, {1.0: top, -1.0: top}, {1.0: zM + 0.02, -1.0: zM + 0.02}, seg=seg)
        via_m += float(np.sum(np.diff(sA)[keep]))
    return on_m, via_m, n_piers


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
    for _kind, _gauge, raw in _tracks(ways):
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
