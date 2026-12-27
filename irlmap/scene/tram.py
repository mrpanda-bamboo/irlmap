"""Tram tracks, rebuilt (round C). Zürich's trams run in the street: the rails are part of the road.

Earlier the rails were separate little boxes 6 mm over a height read at each point; they floated,
sank, flickered and broke up wherever the road was laid onto another one. Now:

- In the street (a drawn road ribbon or the finished paving under the track): each rail is a strip
  draped on exactly those triangles (heights read at every vertex of a 0.5 m x 4-point grid, like the
  road paint), 1.2 cm above them: dark sealing band, steel head, groove on the gauge side. It cannot
  float or sink because it is the road surface itself, shifted up a hair.
- On its own track bed (no road there): a low ballast bed on the smoothed ground with raised rails.
- On bridges with no road deck under the track (a tram line between two carriageways or on its own
  bridge, Hardbrücke): a road deck strip is built for it (drivable asphalt, at the height of the decks
  beside it, else the surface model's bridge height), with the rails embedded in it - a street with a
  tram line, never a ballasted railway viaduct.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from . import roads as R

GAUGE = 1.0              # m, Zürich / Bern / Basel trams (OSM gauge=1000)
STEP = 0.5               # m along the track
STRIP = 0.24             # m: width of each rail's band
LIFT = 0.025             # m above the drawn surface (1.2 cm lost the depth test against the road from 20 m on)
CLIMB = 0.12             # steepest rail in a street
FOLLOW = 0.8             # m: a surface further from the line is another level
FALL = 0.09              # steepest cross fall of a rail band
TILT = 0.10              # m a rail may lie over or under the line of its track (cross fall)
BED_EASE = 8.0           # m over which rails come up from the street onto their own bed
BED_TOP = 2.4            # m: own track bed
BED_H = 0.12
BED_FOOT = 0.5
RAIL_H = 0.14            # m rail head above the bed
CUT = 0.7                # m a track may lie below the bare ground at a bank
FREE_HALF = 1.9          # m: half width of a deck of its own
EDGE_ROOM = 1.75        # m from the axis of a track on a bridge to its parapet
PAIR = 7.0               # m between the axes of two tracks on one deck


def strip_texture(w=64, h=64) -> Image.Image:
    """Across (u 0..1 = STRIP m, gauge side at u = 1): dark sealed band, groove, steel head; along a
    little variation so it is not a ruled line."""
    rng = np.random.default_rng(5)
    u = (np.arange(w) + 0.5) / w * STRIP - STRIP / 2      # m from the rail centre, + = gauge side
    col = np.empty((h, w, 3), np.float32)
    # (rails were invisible from the driver's seat: a mid-grey head 2 cm on dark asphalt; now a bright
    #  polished head, a black groove and the dark bitumen seal along both sides, as one sees them)
    band = np.array([62, 62, 64], np.float32)
    col[:] = band
    seal = np.abs(u) < 0.075
    col[:, seal] = [34, 34, 35]
    head = np.abs(u) < 0.0325
    groove = (u >= 0.0325) & (u < 0.0325 + 0.035)
    lip = (u >= 0.0675) & (u < 0.08)
    col[:, head] = [104, 104, 108]
    col[:, groove] = [12, 12, 13]
    col[:, lip] = [84, 84, 87]
    noise = rng.normal(0, 5, (h, w, 1)).astype(np.float32)
    noise[:, head] *= 0.4
    out = np.clip(col + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(out, "RGB")


def _frame(pts):
    d = np.gradient(pts, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    return np.column_stack([-d[:, 1], d[:, 0]])


def rail_line(pts, z, h):
    """The height rails can take along a surface z (NaN: none, the line h counts): no steeper than CLIMB, never
    under the surface, small ripples of it evened out."""
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    z = np.where(np.isfinite(z), z, h)
    for a, b in ((range(1, len(z)), -1), (range(len(z) - 2, -1, -1), 1)):
        z = z.copy()
        for i in a:                      # (a step up is climbed before it)
            z[i] = max(z[i], z[i + b] - CLIMB * abs(s[i] - s[i + b]))
    return np.maximum(R.smooth_1d(z, 1.5 / max(s[-1] / max(len(z) - 1, 1), 0.05)), z - 0.01)


def _embed(mesh, pts, left, gauge, surf, base, ok):
    """Both rails as strips laid on surf: one unbroken band each along rail_line, that follows the cross fall of the
    surface by up to TILT. Returns metres laid."""
    n = len(pts)
    laid = 0.0
    if n < 2:
        return laid
    cols = np.array([-STRIP / 2, -STRIP / 6, STRIP / 6, STRIP / 2])
    us = (cols + STRIP / 2) / STRIP
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    ok = np.asarray(ok, bool)
    mid = np.asarray(base, float).copy()
    k = np.flatnonzero(ok)
    mid[k] = surf.height(pts[k], mid[k])
    mid = np.where(np.isfinite(mid) & (np.abs(mid - base) < FOLLOW), mid, base)
    line = np.array(base, float)
    for run in R._runs(ok):
        line[run] = rail_line(pts[run], mid[run], np.asarray(base, float)[run])
    for side in (-1.0, 1.0):
        centre = pts + left * side * (gauge / 2 + 0.0325)
        # gauge side (towards the track axis) is -side * left; u = 1 there
        grid = centre[:, None, :] + (-side * left)[:, None, :] * cols[None, :, None]
        Z = np.full((n, len(cols)), np.nan)
        Z[k] = surf.height(grid[k].reshape(-1, 2), np.repeat(line[k], len(cols))).reshape(len(k), len(cols))
        Z = np.where(np.isfinite(Z), np.clip(Z, line[:, None] - TILT, line[:, None] + TILT), line[:, None])
        # each cross-section of the band is a straight line, as steep as a street's cross fall at most and never under
        # the surface: over a bent asphalt edge the 24 cm band was twisted like a ribbon
        fall = np.clip((Z[:, -1] - Z[:, 0]) / STRIP, -FALL, FALL)
        for run in R._runs(ok):
            fall[run] = R.smooth_1d(fall[run], 3.0)
        even = fall[:, None] * cols[None, :]
        # (a step in the paving under one rail alone is climbed like one under both, not within half a metre)
        top = (Z - even).max(axis=1)
        for run in R._runs(ok):
            top[run] = rail_line(centre[run], top[run], line[run])
        Z = even + top[:, None]
        for i in range(n - 1):
            if not (ok[i] and ok[i + 1]):
                continue
            for c in range(len(cols) - 1):
                a, b = grid[i, c], grid[i, c + 1]
                cc, d = grid[i + 1, c + 1], grid[i + 1, c]
                za, zb, zc, zd = Z[i, c] + LIFT, Z[i, c + 1] + LIFT, Z[i + 1, c + 1] + LIFT, Z[i + 1, c] + LIFT
                v0, v1 = s[i], s[i + 1]
                mesh.add_quad("rl_tram", [(*a, za), (*b, zb), (*cc, zc), (*d, zd)], (0.0, 0.0, 1.0),
                              [(us[c], v0), (us[c + 1], v0), (us[c + 1], v1), (us[c], v1)])
            laid += (s[i + 1] - s[i]) / 2
    return laid


def _bed(mesh, pts, left, gauge, zb, ground_z, seg):
    """Own track bed: ballast top, slopes to the ground, raised rails. seg: segments built."""
    from .railways import _bed as bed, _rail_pair

    class T:
        pass
    t = T()
    t.p, t.left, t.gauge = pts, left, gauge
    t.s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    # (its rails come out of the street without a step)
    f = np.ones(len(pts))
    own = np.zeros(len(pts), bool)
    own[:-1] |= seg
    own[1:] |= seg
    for run in R._runs(own):
        d = np.full(run.stop - run.start, 1e9)
        if run.start > 0:
            d = np.minimum(d, t.s[run] - t.s[run.start])
        if run.stop < len(pts):
            d = np.minimum(d, t.s[run.stop - 1] - t.s[run])
        f[run] = np.clip(d / BED_EASE, 0.0, 1.0)
    f = f * f * (3 - 2 * f)
    top = zb + BED_H * f - 0.1 * (1 - f)
    t.h = zb + LIFT + (BED_H + RAIL_H - LIFT) * f
    bed(mesh, t, seg, top, {sd: (pts + left * sd * (BED_TOP / 2 + BED_FOOT), np.minimum(ground_z - 0.06, top - 0.03))
                            for sd in (1.0, -1.0)})
    _rail_pair(mesh, t, np.flatnonzero(seg))
    return float(np.sum(np.diff(t.s)[seg]))


def _level(decks):
    """Two tracks beside each other lie on one deck: where they are less than PAIR m apart they take the
    mean of both heights (fading out where they part), so no step and no parapet stands between them."""
    out = []
    for a, (pts, left, z, seg) in enumerate(decks):
        num, w = np.asarray(z, float).copy(), np.ones(len(pts))
        for b, (q, _, zq, sq) in enumerate(decks):
            if a == b:
                continue
            built = np.zeros(len(q), bool)
            built[:-1] |= sq
            built[1:] |= sq
            if not built.any():
                continue
            q, zq = q[built], np.asarray(zq, float)[built]
            for i in range(0, len(pts), 256):
                d = np.hypot(pts[i:i + 256, None, 0] - q[None, :, 0], pts[i:i + 256, None, 1] - q[None, :, 1])
                k = d.argmin(axis=1)
                dz = np.abs(zq[k] - z[i:i + 256])
                f = np.clip((PAIR - d[np.arange(len(k)), k]) / 2.0, 0, 1) * (dz < 4.0)
                num[i:i + 256] += f * zq[k]
                w[i:i + 256] += f
        out.append((pts, left, R.smooth_1d(num / w, 4.0), seg))
    return out


RAISED = 1.2             # m over the ground (and no street there): the track gets a deck
SHORT = 40.0             # m: a shorter piece of own bed between two streets is asphalt as well


def _runs_only(mask, least):
    """mask without its runs shorter than `least` points."""
    out = np.zeros(len(mask), bool)
    for r in R._runs(mask):
        if r.stop - r.start >= least:
            out[r] = True
    return out


def _deck(pave_mesh, pts, left, zd, seg, sides):
    """Drivable asphalt (pave_asphalt: the paving's material, exported as 1ROAD_paved) from the track
    axis at zd to both edges of `sides`."""
    from .railways import _face
    for i in range(len(pts) - 1):
        j = i + 1
        if not seg[i]:
            continue
        for side in (1.0, -1.0):
            half, ze, _ = sides[side]
            e_i, e_j = pts[i] + side * left[i] * half[i], pts[j] + side * left[j] * half[j]
            _face(pave_mesh, "pave_asphalt", [(*pts[i], zd[i]), (*pts[j], zd[j]), (*e_j, ze[j]), (*e_i, ze[i])],
                  (0, 0, 1), [(q[0] / 4, q[1] / 4) for q in (pts[i], pts[j], e_j, e_i)])


def _at_edge(pts, left, base, on_deck, surf):
    """Points of a track on a road bridge whose carriageway ends less than EDGE_ROOM beside the axis: the deck gets
    wider there (the parapet stood on the rail)."""
    if not on_deck.any():
        return on_deck
    near = np.zeros(len(pts), bool)
    for side in (EDGE_ROOM, -EDGE_ROOM):
        z = surf.height(pts + left * side, base)
        near |= ~(np.abs(z - base) < 0.6)
    near &= on_deck
    n = int(8.0 / STEP)                       # (no bay shorter than the tram: eased in over 8 m on both sides)
    c = np.r_[0, np.cumsum(near)]
    i = np.arange(len(near))
    wide = c[np.minimum(i + n + 1, len(near))] - c[np.maximum(i - n, 0)] > 0
    return wide & on_deck


def _bare(h, zg):
    """Height of a track on bare ground: the ground, but a steep bank is cut into rather than climbed."""
    return np.clip(h, zg - CUT, zg + 0.05)


def _raised(h, z, zg):
    """Which points of a tram line need a deck of their own: h the line, z the street there (NaN none), zg ground.
    -> (street, up). A line that climbs from a square to a bridge has its deck from where it leaves the square
    (the surface within a metre once counted as its street: a lip of half a metre at every ramp)."""
    street = np.isfinite(z) & (np.nan_to_num(z) - h > -1.0) & (np.nan_to_num(z) - h < 1.2)
    street[1:-1] |= street[:-2] & street[2:] & np.isfinite(z[1:-1])      # (single samples between two ribbons)
    high = ~street & (h - np.where(np.isfinite(z) & (z < h), np.maximum(z, zg), zg) > RAISED)
    high = _runs_only(high, 8)
    # (a deck high above the track is not its street: a gap in the paving under the main bridge let the tram bridge
    #  fall onto the river bank for 3 m)
    over = h - np.where(np.isfinite(z) & (np.nan_to_num(z) < h + 1.2), np.minimum(np.nan_to_num(z), h), zg)
    # (the last metre before a bridge already hangs over the slope below its end)
    for e in (0, -1):
        high[e] |= not street[e] and over[e] > 0.4
    up = high.copy()
    for run in R._runs(high):
        for i in range(run.start - 1, -1, -1):
            if over[i] < 0.05:
                break
            up[i] = True
        for i in range(run.stop, len(h)):
            if over[i] < 0.05:
                break
            up[i] = True
    return street & ~up, up


def build(ways, roads, index, ground, pave_mesh, deck=None, log=print, net=None, plates=None):
    """Rails in streets (trams, sidings: tracks.in_street) -> (rails mesh for the roadside, deck structure mesh,
    deck tops). New drivable strips go into pave_mesh (the paving, exported as road). plates: list that takes the
    tram decks (decks.Strip), whose bodies are built with the road bridges."""
    from ..mesh import Mesh
    from . import tracks as K
    from .signage import DrawnSurface, _drawn
    out, slabs, tops = Mesh(), Mesh(), Mesh()
    pave_mesh = pave_mesh if pave_mesh is not None else Mesh()
    drawn = _drawn(roads, index) if roads else None
    pave = DrawnSurface(None, None, meshes=[pave_mesh]) if pave_mesh is not None and not pave_mesh.is_empty() else None
    surf = K.Surfaces(drawn, pave)
    net = net if net is not None else K.Network(ways, ground, surf, deck)
    m_embed = m_bed = m_deck = 0.0
    decks, lines, wider = [], [], []
    for w, q, s, H, G in net:
        if not K.in_street(w):
            continue
        pts, h = net.fine(q, s, H, STEP)
        if len(pts) < 3:
            continue
        zg = np.array([K._num(ground(*p)) for p in pts])
        zg = np.where(np.isfinite(zg), zg, np.interp(np.linspace(0, 1, len(pts)), np.linspace(0, 1, len(G)), G))
        left = _frame(pts)
        zc = surf.height(pts, h)
        street, up = _raised(h, zc, zg)
        base = np.where(street & np.isfinite(zc), zc, h)
        for run in R._runs(up):                 # (the deck begins and ends at the height of the street)
            for e, step in ((run.start, -1), (run.stop - 1, 1)):
                o = e + step
                to = np.nan if not 0 <= o < len(h) else base[o] if street[o] else _bare(h[o], zg[o])
                if abs(to - h[e]) < 1.0:
                    d = np.abs(np.arange(run.start, run.stop) - e) * STEP
                    f = np.clip(1.0 - d / 20.0, 0.0, 1.0)
                    base[run] += (to - h[e]) * f * f * (3 - 2 * f)
        if up.any():
            seg = up[:-1] | up[1:]
            decks.append((pts, left, base, seg))
            m_deck += float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)[seg]))
        if K.is_tram(w):
            wide = _at_edge(pts, left, base, street & (base - zg > RAISED), surf)
            if wide.any():
                wider.append((pts, left, base, wide[:-1] & wide[1:]))
        lines.append((pts, left, K.gauge_of(w), zg, base, street | up, K.is_tram(w)))
    # sidings in a street where the survey's hard surface has a gap: asphalt under them, no ballast; short bits
    # of a tram's own bed between two streets as well
    strip = 0.0
    for pts, left, gauge, zg, base, street, tram in lines:
        own = ~street
        for run in R._runs(own):
            inner = run.start > 0 or run.stop < len(own)
            if tram and not (inner and run.stop - run.start < SHORT / STEP):
                continue
            k = np.arange(max(run.start - 1, 0), min(run.stop + 1, len(own)))
            z = R.smooth_1d(np.where(own[k], _bare(base[k], zg[k]), base[k]), 3.0)
            z[~own[k]] = base[k][~own[k]] - 0.01
            _deck(pave_mesh, pts[k], left[k], z, np.ones(len(k) - 1, bool),
                  {sd: (np.full(len(k), 1.5), z - 0.01, None) for sd in (1.0, -1.0)})
            base[k] = np.where(own[k], z, base[k])
            street[k] = True
            strip += len(k) * STEP
    # one platform per bridge: carriageways, tram decks and what lies between them (scene/decks.py)
    from . import bridges as B
    from . import decks as D
    from . import validate as V
    strips = [D.Strip(P, Z, FREE_HALF, FREE_HALF, kind="tram", rank=-1.0, style=("concrete", "concrete"), seg=S)
              for P, L, Z, S in _level(decks) + wider]
    F = D.Field(D.road_strips(roads or []) + strips)
    m2 = 0.0
    if F.n:
        flat = lambda P, near: surf.height(P, near)
        plate = Mesh()
        m2 = D.fill(F, plate, flat if drawn is not None else None)
        if drawn is not None:
            for q in plate.parts.values():
                D.settle(q, lambda P, near: drawn.height(P, near=near), at=D.CLOSE)
        pave_mesh.extend(plate)
        D.fill(F, tops)
    n_piers = 0
    if strips:
        below = V.Carriageways(roads or [], inset=-B.PIER_CLEAR)
        own = V.Carriageways(roads or [], [k for k, r in enumerate(roads or []) if r.bridge and not r.tunnel], inset=-1.0)
        rails = B.RailIndex(B.rail_lines(ways))
        for q in strips:
            for run in R._runs(q.seg):
                k = slice(run.start, run.stop + 1)
                if run.stop - run.start < 6:
                    continue
                pr = own._pairs(np.concatenate([q.P[k] + o for o in ((0, 0), (4, 0), (-4, 0), (0, 4), (0, -4))]),
                                np.tile(q.z[k] - 1.5, 5), np.tile(q.z[k] + 1.5, 5)) if own else None
                alone = np.ones(run.stop + 1 - run.start, bool)       # (beside a road deck its piers carry both)
                if pr is not None:
                    alone[pr[0][np.abs(pr[2] - np.tile(q.z[k], 5)[pr[0]]) < 1.0] % len(alone)] = False
                n_piers += B.supports(slabs, q.P[k], q.z[k], (FREE_HALF, FREE_HALF), ground, below, rails, alone=alone)
    if plates is not None:
        plates.extend(strips)
    if strips or strip or m2:
        surf = K.Surfaces(drawn, DrawnSurface(None, None, meshes=[pave_mesh]))
    for pts, left, gauge, zg, base, street, _ in lines:
        m_embed += _embed(out, pts, left, gauge, surf, base, street)
        own = ~street                         # own track bed where there is no street
        if own.sum() >= 3:
            zb = np.maximum(R.smooth_1d(zg, 4.0), zg - 0.08)
            m_bed += _bed(out, pts, left, gauge, zb, zg, ~(street[:-1] & street[1:]))
    if m_embed or m_bed or m_deck:
        log(f"Trams: {m_embed / 1000:.1f} km in the street, {m_bed / 1000:.1f} km on own track bed, "
            f"{strip / 1000:.1f} km of asphalt laid under them, {m_deck / 1000:.2f} km of deck built for trams on bridges ({n_piers} piers), "
            f"{m2:.0f} m² between the lanes of bridges closed")
    return out, slabs, tops
