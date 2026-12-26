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
SPREAD = 0.15            # m: a strip cell whose corners differ more than this from their plane spans two levels
BED_TOP = 2.4            # m: own track bed
BED_H = 0.12
BED_FOOT = 0.5
RAIL_H = 0.14            # m rail head above the bed
DECK_W = 3.2             # m: deck strip built for a tram on a bridge with no road deck under it
FREE_HALF = 1.9          # m: half width towards an open side (parapet on it)
JOIN = 7.0               # m: a carriageway this near at the same height: one deck with it, no gap, no parapet
JOIN_DZ = 0.8
PAIR = 7.0               # m between the axes of two tracks on one deck
GAP_PROBE = (1.4, 2.0, 2.6, 3.2)   # m either side: decks beside the track (a tram between two carriageways)
BRIDGE_MIN = 2.0         # m: the surface model must stand this far above the ground for a deck of its own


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


def _embed(mesh, pts, left, gauge, surf, base, ok):
    """Both rails as strips draped on surf (heights at every grid vertex). Returns metres laid."""
    n = len(pts)
    laid = 0.0
    cols = np.array([-STRIP / 2, -STRIP / 6, STRIP / 6, STRIP / 2])
    us = (cols + STRIP / 2) / STRIP
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    for side in (-1.0, 1.0):
        centre = pts + left * side * (gauge / 2 + 0.0325)
        # gauge side (towards the track axis) is -side * left; u = 1 there
        grid = centre[:, None, :] + (-side * left)[:, None, :] * cols[None, :, None]
        G = grid.reshape(-1, 2)
        Z = surf.height(G, np.repeat(base, len(cols))).reshape(n, len(cols))
        for i in range(n - 1):
            if not (ok[i] and ok[i + 1]):
                continue
            q = np.r_[Z[i], Z[i + 1]]
            if not np.isfinite(q).all() or np.ptp(q) > SPREAD + abs(base[i + 1] - base[i]):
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
    top = zb + BED_H
    t.h = top + RAIL_H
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


def _sides(pts, left, z, surf):
    """How far a tram deck reaches on either side: to the carriageway or the other track's deck beside
    it (JOIN m at most, about the same height), else FREE_HALF. -> {side: (half width, edge height, joined)}."""
    out = {}
    offs = np.arange(DECK_W / 2 + 0.05, JOIN + 0.01, 0.25)
    for side in (1.0, -1.0):
        half = np.full(len(pts), FREE_HALF)
        ze = np.asarray(z, float).copy()
        joined = np.zeros(len(pts), bool)
        for off in offs:
            todo = ~joined
            if not todo.any():
                break
            h = np.full(len(pts), np.nan)
            h[todo] = surf.height(pts[todo] + side * left[todo] * off, z[todo])
            hit = np.isfinite(h) & (np.abs(h - z) < JOIN_DZ)
            half[hit], ze[hit], joined[hit] = off + 0.15, h[hit] - 0.015, True
        # single samples: one missed probe is no gap, one lucky one no bridge to the other side
        for i in range(1, len(pts) - 1):
            if joined[i - 1] and joined[i + 1] and not joined[i]:
                half[i], ze[i], joined[i] = (half[i - 1] + half[i + 1]) / 2, (ze[i - 1] + ze[i + 1]) / 2, True
        out[side] = (half, ze, joined)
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


def _structure(slabs, pts, left, zd, seg, sides, ground, below, rails):
    """The concrete under a tram deck: slab, parapets on the open sides only, piers where it stands
    alone (beside a road deck that deck's piers carry both)."""
    from .bridges import viaduct
    n = 0
    for run in R._runs(seg):
        k = slice(run.start, run.stop + 1)        # segments a..b-1 -> points a..b
        if run.stop - run.start < 3:
            continue
        (hl, zl, jl), (hr, zr, jr) = (tuple(v[k] for v in sides[1.0]), tuple(v[k] for v in sides[-1.0]))
        top = np.minimum(zd[k], np.minimum(zl, zr)) - 0.05
        walls = (~(jl[:-1] | jl[1:]), ~(jr[:-1] | jr[1:]))
        n += viaduct(slabs, pts[k], top, (hl, hr), ground, below, rails, walls=walls, alone=~(jl | jr), solid=3.4)[0]
    return n


def build(ways, roads, index, ground, pave_mesh, deck=None, log=print, net=None):
    """Rails in streets (trams, sidings: tracks.in_street) -> (rails mesh for the roadside, deck structure mesh,
    deck tops). New drivable strips go into pave_mesh (the paving, exported as road)."""
    from ..mesh import Mesh
    from . import tracks as K
    from .signage import DrawnSurface, _drawn
    out, slabs, deck_tops = Mesh(), Mesh(), Mesh()
    tops = Mesh()
    drawn = _drawn(roads, index) if roads else None
    pave = DrawnSurface(None, None, meshes=[pave_mesh]) if pave_mesh is not None and not pave_mesh.is_empty() else None
    surf = K.Surfaces(drawn, pave)
    net = net if net is not None else K.Network(ways, ground, surf, deck)
    m_embed = m_bed = m_deck = 0.0
    decks, lines = [], []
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
        street = np.isfinite(zc) & (np.abs(zc - h) < 1.0)
        street[1:-1] |= street[:-2] & street[2:]                  # (single samples between two ribbons)
        base = np.where(street & np.isfinite(zc), zc, h)
        up = ~street & (h - zg > RAISED)
        up = _runs_only(up, 8)
        if up.any():
            # (one deck from street to street: it reaches a little onto the surface it leaves)
            seg = up[:-1] | up[1:]
            decks.append((pts, left, np.where(up, h, base), seg))
            _deck(tops, pts, left, h, seg, {sd: (np.full(len(pts), DECK_W / 2), h, None) for sd in (1.0, -1.0)})
            m_deck += float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)[seg]))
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
            z = R.smooth_1d(np.where(own[k], zg[k] + 0.05, base[k]), 3.0)
            z[~own[k]] = base[k][~own[k]] - 0.01
            _deck(pave_mesh, pts[k], left[k], z, np.ones(len(k) - 1, bool),
                  {sd: (np.full(len(k), 1.5), z - 0.01, None) for sd in (1.0, -1.0)})
            base[k] = np.where(own[k], z, base[k])
            street[k] = True
            strip += len(k) * STEP
    tracks = lines
    # the decks first (every track's, so two tracks and the road beside them become one deck), then the
    # rails on top of them
    n_piers = 0
    decks = _level(decks)
    if strip and not decks:
        surf = K.Surfaces(drawn, DrawnSurface(None, None, meshes=[pave_mesh]))
    if decks:
        from . import bridges as B
        from . import validate as V
        below = V.Carriageways(roads or [], inset=-B.PIER_CLEAR)
        lines = B.RailIndex(B.rail_lines(ways))
        beside = K.Surfaces(drawn, pave)
        beside.parts.append(DrawnSurface(None, None, meshes=[tops]))
        for P, L, Z, S in decks:
            sides = _sides(P, L, Z, beside)
            _deck(pave_mesh, P, L, Z, S, sides)
            _deck(deck_tops, P, L, Z, S, sides)
            n_piers += _structure(slabs, P, L, Z, S, sides, ground, below, lines)
        surf = K.Surfaces(drawn, DrawnSurface(None, None, meshes=[pave_mesh]))
    for pts, left, gauge, zg, base, street, _ in tracks:
        m_embed += _embed(out, pts, left, gauge, surf, base, street)
        own = ~street                         # own track bed where there is no street
        if own.sum() >= 3:
            zb = np.maximum(R.smooth_1d(zg, 4.0), zg - 0.08)
            m_bed += _bed(out, pts, left, gauge, zb, zg, ~(street[:-1] & street[1:]))
    if m_embed or m_bed or m_deck:
        log(f"Trams: {m_embed / 1000:.1f} km in the street, {m_bed / 1000:.1f} km on own track bed, "
            f"{strip / 1000:.1f} km of asphalt laid under them, {m_deck / 1000:.2f} km of deck built for trams on bridges ({n_piers} piers)")
    return out, slabs, deck_tops
