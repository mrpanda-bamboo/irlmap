"""Steel guard rails (W-beam) and the ends of bridges.

One continuous line per side of the road: over the bridge, over its approach and along the drop beside the road,
whatever pieces the road consists of; free ends run down into the ground. Before (user feedback, mountain road test) a bridge
had a concrete wall that began and ended in mid air, rails stood only where OSM happened to have one, and between the
deck and the bank beside it one looked through into the sky.

Rails: where OSM has them, on bridges outside built-up areas, APPROACH m before and after such a bridge, and where the
ground falls away beside the road. `wings` closes the bridge ends: a low concrete wall carries the road edge on from the
abutment until the bank is up to the road."""

from __future__ import annotations

import numpy as np

from . import roads as R
from . import roadside as RS

OFF = 0.55              # rail line beyond the carriageway edge (on a bridge: on the edge beam)
LOW, HIGH = 0.45, 0.78  # beam above the road edge
APPROACH = 24.0         # m of rail before and after a bridge
DROP_MAIN, DROP_SIDE = 1.6, 2.4     # ground this far below the edge 3 m beside it (route and main roads / others)
GAP, EXTEND, SHORT = 20, 8, 14      # m: gaps closed, rail before a drop, shortest rail
JOIN = 2.2              # m: rail ends this close are one rail
WHOLE = 5.0             # m: a shorter rail is left out (its two lowered ends made a crumpled stump)
TAPER = 8.0             # m over which a free end goes down
WAVE = ((0.0, 0.0), (0.075, 0.13), (0.075, 0.32), (0.0, 0.5), (0.075, 0.68), (0.075, 0.87), (0.0, 1.0))
WING_MAX = 30           # m of wing wall at most
WING_MIN = 3
WING_LEVEL = 0.6         # m: asphalt beside the road edge less than this off its height: no wing there
WING_GAP = 0.3          # bank this much below the road edge: the wing goes on
EDGE_BEAM = 0.15        # edge beam of a bridge with guard rails above the road


def _near(points, q, reach):
    """Is one of `points` within reach of q (n, 2)?"""
    out = np.zeros(len(q), bool)
    if len(points):
        for a in range(0, len(q), 400):
            d = np.hypot(q[a:a + 400, None, 0] - points[None, :, 0], q[a:a + 400, None, 1] - points[None, :, 1])
            out[a:a + 400] = (d < reach).any(axis=1)
    return out


def _spread(mask, k):
    return np.convolve(mask.astype(float), np.ones(2 * k + 1))[k:k + len(mask)] > 0 if len(mask) else mask


def _close(mask, k):
    m = np.r_[np.zeros(k, bool), mask, np.zeros(k, bool)]
    return ~_spread(~_spread(m, k), k)[k:len(m) - k]


def _side(r, side):
    d = r.dirs()
    out = side * np.column_stack([-d[:, 1], d[:, 0]])
    fl = r.flare if r.flare is not None and len(r.flare) == len(r.pts) else np.zeros(len(r.pts))
    return d, out, r.hw + fl


def _edge_z(r, side, i, hw):
    k = min(i, len(r.pts) - 2)
    return float(r.surface_z(k, float(i - k), side * hw))


class _Level:
    """Points on another carriageway at about their own height (a track 2 m lower beside a bridge end is
    no reason to interrupt the rail above it)."""

    def __init__(self, roads, margin):
        from . import validate
        self.roads, self.cw = roads, validate.Carriageways(roads, inset=-margin)

    def __call__(self, ri, q, z):
        out = np.zeros(len(q), bool)
        pr = self.cw._pairs(q, z - 60.0, z + 60.0) if self.cw and len(q) else None
        if pr is not None:
            P, K, zr = pr
            ok = (K != ri) & ~np.isin(K, list(self.roads[ri].linked)) & (np.abs(zr - z[P]) < 1.2)
            out[P[ok]] = True
        return out


def _joints(roads):
    """[(ground road, its end 0 / -1, bridge road)] where a street goes on or off a bridge."""
    ends = []
    for k, r in enumerate(roads):
        if r.bridge and not r.tunnel and r.z is not None and len(r.pts) > 1:
            ends += [(k, r.pts[0], r.z[0]), (k, r.pts[-1], r.z[-1])]
    out = []
    if ends:
        E = np.array([e[1] for e in ends])
        for k, r in enumerate(roads):
            if r.bridge or r.tunnel or r.z is None or len(r.pts) < 4:
                continue
            for end in (0, -1):
                for m in np.flatnonzero(np.hypot(*(E - r.pts[end]).T) < 0.6):
                    if abs(ends[m][2] - r.z[end]) < 0.5:
                        out.append((k, end, ends[m][0]))
    return out


def lines(roads, index, ground, osm=(), decks=(), on_paved=None, near_house=None):
    """[(base (n, 2), road edge height (n,), outwards (n, 2))], joined to whole rails.
    osm: such lines from OSM; decks: from the bridges (bridges.build)."""
    runs = [tuple(np.asarray(a, float) for a in q) for q in list(osm) + list(decks)]
    taken = np.concatenate([q[0] for q in runs]) if runs else np.zeros((0, 2))
    forced = {}
    level = _Level(roads, 0.5)
    railed = {(ri, side) for ri, side in getattr(decks, "edges", ())}
    for k, end, bi in _joints(roads):
        B, r = roads[bi], roads[k]
        same = float(np.dot(B.dirs()[0 if np.hypot(*(B.pts[0] - r.pts[end])) < 0.7 else -1], r.dirs()[end])) > 0
        for side in (-1.0, 1.0):
            if (bi, side if same else -side) in railed:
                forced.setdefault((k, side), []).append(end)
    for ri, r in enumerate(roads):
        if r.bridge or r.tunnel or r.ring or r.z is None or r.surface != "asphalt" or len(r.pts) < 4:
            continue
        if not (r.on_route or r.priority >= 3) and not any((ri, s) in forced for s in (-1.0, 1.0)):
            continue
        n = len(r.pts)
        urban = np.asarray(r.urban, bool) if r.urban is not None and len(r.urban) == n else np.zeros(n, bool)
        drawn = R.drawn(r) if r.keep is not None else np.ones(n, bool)
        limit = DROP_MAIN if (r.on_route or r.priority >= 5) else DROP_SIDE
        for side in (-1.0, 1.0):
            d, out, hw = _side(r, side)
            base = r.pts + out * (hw + OFF)[:, None]
            ze = np.array([_edge_z(r, side, i, hw[i]) for i in range(n)])
            free = drawn & ~level(ri, base, ze) & ~_near(taken, base, 1.6)
            if r.cut is not None and len(r.cut) == n:
                free &= ~np.isfinite(r.cut[:, int(side > 0)])        # (a level wall stands there)
            if near_house is not None:
                free &= ~near_house(base)
            if on_paved is not None:
                free &= ~(on_paved(base[:, 0], base[:, 1]) & urban)
            if RS._wants_walk(r, side):
                free &= ~urban
            need = np.zeros(n, bool)
            for reach, more in ((3.0, 0.0), (6.0, 1.6)):
                g = RS._heights(ground, r.pts + out * (hw + reach)[:, None])
                need |= np.where(np.isnan(g), 0.0, ze - g) > limit + more + np.where(urban, 1.0, 0.0)
            need = _spread(_close(need, GAP // 2), EXTEND)
            must = np.zeros(n, bool)
            for end in forced.get((ri, side), ()):
                m = int(APPROACH / R.STEP)
                must[slice(0, m) if end == 0 else slice(max(n - m, 0), n)] = True
            for run in R._runs((need | must) & free):
                if run.stop - run.start < SHORT and not must[run].any():
                    continue
                if run.stop - run.start >= 2:
                    runs.append((base[run], ze[run], out[run]))
    return join(runs)


AIR = 1.6               # m of fall under a rail: it stands on a deck's edge beam
FENCE_FALL = 2.3        # m the ground falls within 3 m
FENCE_REACH = 8.2       # m beyond the road edge that are looked at


def guard_drops(mesh, roads, surfaces, solids, log=print) -> int:
    """Rails where the finished scene still lets a car fall: behind footways, at the edge of squares beside a
    street. surfaces / solids: triangles of everything one drives or stands on / of everything that stops a car."""
    from .. import native

    solids = [np.asarray(t, float) for t in solids if len(t)]
    surfaces = [np.asarray(t, float) for t in surfaces if len(t)]
    if native.lib is None or not surfaces:
        return 0
    T = np.concatenate(surfaces + solids)
    o = np.r_[T[:, 0, :2].mean(axis=0), 0.0]
    b = native.Bvh(T - o, np.r_[np.full(sum(map(len, surfaces)), 1, np.uint8), np.full(sum(map(len, solids)), 2, np.uint8)])
    level = _Level(roads, 0.4)
    offs = np.arange(0.3, FENCE_REACH + 3.0, 0.25)
    inside, w = offs <= FENCE_REACH, 12
    runs = []
    for ri, r in enumerate(roads):
        if r.tunnel or r.ring or r.z is None or r.surface != "asphalt" or len(r.pts) < 8:
            continue
        if not (r.on_route or r.priority >= 3):
            continue
        n = len(r.pts)
        drawn = R.driven(r) if r.keep is not None else np.ones(n, bool)
        for side in (-1.0, 1.0):
            d, out, hw = _side(r, side)
            ze = np.array([_edge_z(r, side, i, hw[i]) for i in range(n)])
            q = r.pts[:, None] + out[:, None] * (hw[:, None] + offs)[..., None]
            org = np.column_stack([q.reshape(-1, 2), np.repeat(ze + 2.0, len(offs))]) - o
            t, i, _ = b.cast(org, (0, 0, -1), 60.0, want=1)
            H = np.where(i >= 0, org[:, 2] - t, np.nan).reshape(n, len(offs))
            flat_to = np.where((np.abs(H - ze[:, None]) < 0.6) & np.isfinite(H), 0, 1).cumsum(axis=1) == 0
            last = flat_to.sum(axis=1) - 1                         # (the last point level with the road)
            k = np.arange(n)
            far = np.minimum(last + w, len(offs) - 1)
            fall = (last >= 0) & inside[np.maximum(last, 0)] & (ze - np.where(np.isnan(H[k, far]), np.inf, H[k, far]) > FENCE_FALL) \
                & np.isfinite(H[k, far])
            stop = np.zeros(n, bool)
            for up in (0.35, 0.72):
                a = np.column_stack([r.pts + out * hw[:, None], ze + up]) - o
                stop |= b.cast(a, np.column_stack([out, np.zeros(n)]), offs[far], want=2)[1] >= 0
            need = _spread(_close(fall & ~stop, 6), 4) & (last >= 0) & drawn
            at = np.maximum(offs[np.maximum(last, 0)] - 0.15, OFF)
            for run in R._runs(need):
                m = run.stop - run.start
                if m < 8 or (fall & ~stop)[run].sum() < 4:
                    continue
                # nearest edge of the neighbours, then eased: the rail never swings out over the drop
                x = np.pad(at[run], 4, mode="edge")
                x = np.lib.stride_tricks.sliding_window_view(x, 9).min(axis=1)
                x = np.convolve(np.pad(x, 4, mode="edge"), np.ones(9) / 9, "valid")
                x = np.minimum(x, at[run])
                base = r.pts[run] + out[run] * (hw[run] + x)[:, None]
                ok = ~level(ri, base, ze[run])
                g = ze[run]
                for part in R._runs(ok):
                    if part.stop - part.start >= 6:
                        runs.append((base[part], g[part], out[run][part]))
    # (both sides' roads may find the same edge: the first keeps it)
    kept, taken = [], np.zeros((0, 2))
    for q in sorted(runs, key=lambda q: -len(q[0])):
        free = ~_near(taken, q[0], 1.5)
        for part in R._runs(free):
            if part.stop - part.start >= 6:
                kept.append(tuple(a[part] for a in q))
                taken = np.concatenate([taken, q[0][part]])
    kept = join(kept)
    m = sum(beam(mesh, *q, taper=2.0) for q in kept)
    log(f"Roadside: {m / 1000:.2f} km of guard rails behind footways and squares in {len(kept)} pieces")
    return len(kept)


def join(runs):
    """Runs whose ends meet become one line."""
    runs = [list(q) for q in runs if len(q[0]) >= 2]
    ends = [(i, e) for i in range(len(runs)) for e in (0, -1)]
    link = {}
    if ends:
        P = np.array([[*runs[i][0][e], runs[i][1][e]] for i, e in ends])
        O = np.array([runs[i][2][e] for i, e in ends])
        cand = []
        for a in range(len(ends)):
            d = np.hypot(P[:, 0] - P[a, 0], P[:, 1] - P[a, 1])
            for b in np.flatnonzero((d < JOIN) & (np.abs(P[:, 2] - P[a, 2]) < 0.4)):
                if b > a and ends[a][0] != ends[b][0] and O[a] @ O[b] > 0.5:
                    cand.append((d[b], a, int(b)))
        for _, a, b in sorted(cand):
            if a not in link and b not in link:
                link[a], link[b] = b, a
    done, out = set(), []
    for start in sorted(range(len(ends)), key=lambda a: a in link):      # free ends first, rings last
        i, e = ends[start]
        if i in done:
            continue
        parts, at = [], start
        while True:
            i, e = ends[at]
            if i in done:
                break
            done.add(i)
            parts.append([np.asarray(a)[::1 if e == 0 else -1] for a in runs[i]])
            other = 2 * i + (1 if e == 0 else 0)
            if other not in link:
                break
            at = link[other]
        base, z, o = (np.concatenate([p[k] for p in parts]) for k in range(3))
        # the pieces meet within a step or overlap a little: points going back are dropped
        keep = [0]
        for k in range(1, len(base)):
            v = base[k] - base[keep[-1]]
            t = np.array([-o[k][1], o[k][0]])
            if np.hypot(*v) > 0.35 and (len(keep) < 2 or v @ (base[keep[-1]] - base[keep[-2]]) > 0):
                keep.append(k)
        base, z, o = base[keep], z[keep], o[keep]
        if len(base) >= 3:
            for a in (base, o):
                a[1:-1] = (a[:-2] + 2 * a[1:-1] + a[2:]) / 4
            z[1:-1] = (z[:-2] + 2 * z[1:-1] + z[2:]) / 4
            o /= np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-9)
        out.append((base, z, o))
    return out


def beam(mesh, base, z, out, ground=None, taper=TAPER) -> float:
    """One rail with its wave profile, posts every 2 m and lowered ends. Returns its length."""
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(base, axis=0), axis=1))]
    L = float(s[-1])
    if L < 1.0:
        return 0.0
    tp = min(taper, L / 3)
    f = np.clip(np.minimum(s, L - s) / tp, 0.0, 1.0)
    f = f * f * (3 - 2 * f)
    # over a drop (the end of a bridge deck, a ramp joining it) nothing carries an end that turns away
    g_ = np.array([np.nan if ground is None or (v := ground(*b)) is None else float(v) for b in base])
    air = np.isfinite(g_) & (g_ < z - AIR)
    if air[s < tp].any():
        f = np.where(s < L / 2, 1.0, f)
    if air[s > L - tp].any():
        f = np.where(s > L / 2, 1.0, f)
    edge = z.copy()
    base = base + out * (0.5 * (1 - f))[:, None]                      # the ends turn away from the road
    z = z - (HIGH + 0.08) * (1 - f)
    d = np.gradient(base, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    inner = -out
    for a in range(len(base) - 1):
        b = a + 1
        for (x0, h0), (x1, h1) in zip(WAVE[:-1], WAVE[1:]):
            z0, z1 = LOW + (HIGH - LOW) * h0, LOW + (HIGH - LOW) * h1
            q = [(*(base[a] + inner[a] * x0), z[a] + z0), (*(base[b] + inner[b] * x0), z[b] + z0),
                 (*(base[b] + inner[b] * x1), z[b] + z1), (*(base[a] + inner[a] * x1), z[a] + z1)]
            n3 = np.r_[inner[a], -(x1 - x0) / (z1 - z0)]
            uv = [(s[a] / 4, h0), (s[b] / 4, h0), (s[b] / 4, h1), (s[a] / 4, h1)]
            RS._face(mesh, "rs_rail", q, n3, uv)
            RS._face(mesh, "rs_rail", q, -n3, uv)
    for at in np.arange(min(tp, 1.0), L, 2.0):
        k = int(np.argmin(np.abs(s - at)))
        g = ground(*base[k]) if ground is not None else None
        foot = z[k] - 0.5 if g is None or not np.isfinite(g) else min(z[k] - 0.1, max(float(g), z[k] - 1.5) - 0.3)
        if air[k]:
            foot = edge[k] - 0.15                                    # (it stands on the edge beam)
        if z[k] + HIGH - 0.05 > foot + 0.1 and f[k] > 0.3:
            RS._post(mesh, "rs_metal", base[k] + out[k] * 0.09, d[k], out[k], foot, z[k] + HIGH - 0.05, 0.08)
    return L


def wings(mesh, roads, index, ground, beam_h=None, asphalt=None) -> int:
    """Low walls from the bridge ends along the road edge until the bank reaches the road.
    asphalt(points, heights) -> height of the drawn road or paving there (NaN: none): where it lies at about the
    road's level the wing ends (it stood as a lone block between two lanes: the ground is lower under them).
    beam_h(bridge road, side) -> height of the bridge's own edge above the road there."""
    built = 0
    level = _Level(roads, 0.05)
    for k, end, bi in _joints(roads):
        r = roads[k]
        if r.surface != "asphalt" and r.priority < 2:
            continue
        n = len(r.pts)
        order = np.arange(n) if end == 0 else np.arange(n)[::-1]
        order = order[:WING_MAX]
        same = float(np.dot(roads[bi].dirs()[0 if np.hypot(*(roads[bi].pts[0] - r.pts[end])) < 0.7 else -1], r.dirs()[end])) > 0
        for side in (-1.0, 1.0):
            d, out, hw = _side(r, side)
            top = EDGE_BEAM if beam_h is None else beam_h(bi, side if same else -side)
            if top is None:
                continue
            inn = r.pts + out * (hw + R.SKIRT)[:, None]
            outer = inn + out * R.PARAPET[0]
            g = RS._heights(ground, (outer + out * 0.25)[order])
            ze = np.array([_edge_z(r, side, int(i), hw[i]) for i in order])
            hit = level(k, inn[order], ze) | level(k, outer[order], ze)
            if asphalt is not None:
                near = np.array([asphalt((outer + out * d_)[order], ze) for d_ in (0.25, 0.8)])
                hit |= (np.abs(np.nan_to_num(near, nan=1e6) - ze) < WING_LEVEL).any(axis=0)
            m = 0
            while m < len(order) and not hit[m] and np.isfinite(g[m]) and (ze[m] - g[m] > WING_GAP or m <= WING_MIN):
                m += 1
            if m < 2:
                continue
            idx, g, ze = order[:m], g[:m], ze[:m]
            s = np.arange(m) * R.STEP
            fade = np.clip((s[-1] - s) / min(4.0, s[-1]), 0.0, 1.0)     # its top runs down to the road edge
            zt = ze + 0.03 + (top - 0.03) * fade
            zb = np.minimum(g, ze) - 1.0
            for a in range(m - 1):
                i, j = idx[a], idx[a + 1]
                o3 = np.r_[out[i], 0.0]
                u = [(s[a] / 2, 0), (s[a + 1] / 2, 0)]
                for p, w, lo in ((inn, -o3, ze - 0.3), (outer, o3, zb)):
                    RS._face(mesh, "irl_concrete", [(*p[i], lo[a]), (*p[j], lo[a + 1]), (*p[j], zt[a + 1]), (*p[i], zt[a])], w,
                          [(u[0][0], lo[a] / 2), (u[1][0], lo[a + 1] / 2), (u[1][0], zt[a + 1] / 2), (u[0][0], zt[a] / 2)])
                RS._face(mesh, "irl_concrete", [(*inn[i], zt[a]), (*inn[j], zt[a + 1]), (*outer[j], zt[a + 1]), (*outer[i], zt[a])],
                      (0, 0, 1), [u[0], u[1], (u[1][0], 0.2), (u[0][0], 0.2)])
            e = idx[-1]
            away = r.pts[e] - r.pts[idx[-2]]
            RS._face(mesh, "irl_concrete", [(*inn[e], zb[-1]), (*outer[e], zb[-1]), (*outer[e], zt[-1]), (*inn[e], zt[-1])],
                  (*away, 0.0), [(0, 0), (0.2, 0), (0.2, 0.5), (0, 0.5)])
            built += 1
    return built


class Decks(list):
    """Rail lines of the bridges; edges = {(road, side)} that have one."""

    def __init__(self):
        super().__init__()
        self.edges = set()


def build(mesh, roads, index, ground, osm=(), decks=(), on_paved=None, near_house=None, log=print) -> list:
    """All rails into mesh (rs_rail, rs_metal)."""
    all_ = [q for q in lines(roads, index, ground, osm, decks, on_paved, near_house)
            if np.linalg.norm(np.diff(q[0], axis=0), axis=1).sum() >= WHOLE]
    m = sum(beam(mesh, *q, ground=ground) for q in all_)
    log(f"Roadside: {m / 1000:.2f} km of guard rails in {len(all_)} pieces")
    return all_
