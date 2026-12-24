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


def _tram_ways(ways):
    for w in ways:
        t = w.tags
        if t.get("railway") != "tram" or len(w.pts) < 2:
            continue
        if t.get("tunnel") not in (None, "no") or t.get("covered") == "yes":
            continue
        g = t.get("gauge", "")
        gauge = int(g) / 1000.0 if g.isdigit() else GAUGE
        yield gauge, np.asarray(w.pts, float), t.get("bridge") not in (None, "no")


def _frame(pts):
    d = np.gradient(pts, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    return np.column_stack([-d[:, 1], d[:, 0]])


def _med(z, k=4):
    fin = np.isfinite(z)
    return np.array([np.nanmedian(z[max(0, i - k):i + k + 1]) if fin[max(0, i - k):i + k + 1].any() else np.nan
                     for i in range(len(z))])


class Surface:
    """Drawn roads + finished paving (+ the deck strips built here): height closest to `near`."""

    def __init__(self, drawn, pave):
        self.parts = [s for s in (drawn, pave) if s is not None]

    def height(self, pts, near):
        z = np.full(len(pts), np.nan)
        for s in self.parts:
            zz = s.height(pts, near=near)
            better = np.isfinite(zz) & (np.isnan(z) | (np.abs(zz - near) < np.abs(z - near)))
            z = np.where(better, zz, z)
        return z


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
    from .railways import _face, _rails, TILE_U
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    top = zb + BED_H
    half = BED_TOP / 2
    for i in range(len(pts) - 1):
        j = i + 1
        if not seg[i]:
            continue
        a_l, a_r = pts[i] + left[i] * half, pts[i] - left[i] * half
        b_l, b_r = pts[j] + left[j] * half, pts[j] - left[j] * half
        u0, u1 = s[i] / TILE_U, s[j] / TILE_U
        _face(mesh, "rl_ballast", [(*a_r, top[i]), (*b_r, top[j]), (*b_l, top[j]), (*a_l, top[i])],
              (0, 0, 1), [(u0, 1), (u1, 1), (u1, 0), (u0, 0)])
        for side, (ea, eb) in ((1.0, (a_l, b_l)), (-1.0, (a_r, b_r))):
            fa, fb = ea + left[i] * side * BED_FOOT, eb + left[j] * side * BED_FOOT
            _face(mesh, "rl_slope", [(*ea, top[i]), (*eb, top[j]), (*fb, ground_z[j] - 0.06), (*fa, ground_z[i] - 0.06)],
                  (*(left[i] * side), 0.6), [(u0, 0), (u1, 0), (u1, 0.25), (u0, 0.25)])
    t = top + RAIL_H
    _rails(mesh, pts, left, gauge, {1.0: t, -1.0: t}, {1.0: top + 0.02, -1.0: top + 0.02}, seg=seg)
    return float(np.sum(np.diff(s)[seg]))


def _nosag(z, tol=0.4):
    """A bridge deck never dips between two higher places: values under the lower of the two crests
    around them (by more than tol) are holes in the surface model; bridged in a straight line."""
    z = np.asarray(z, float)
    f = np.isfinite(z)
    if f.sum() < 3:
        return z
    low = np.where(f, z, -np.inf)
    rim = np.minimum(np.maximum.accumulate(low), np.maximum.accumulate(low[::-1])[::-1])
    good = f & (z >= rim - tol)
    at = np.flatnonzero(good)
    k = np.arange(len(z))
    return np.where(good | (k < at[0]) | (k > at[-1]), z, np.interp(k, at, z[at]))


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
        n += viaduct(slabs, pts[k], top, (hl, hr), ground, below, rails, walls=walls, alone=~(jl | jr))[0]
    return n


def build(ways, roads, index, ground, pave_mesh, deck=None, log=print):
    """Tram tracks -> (rails mesh for the roadside, deck structure mesh, deck tops). New drivable deck strips go into
    pave_mesh (the paving, exported as road)."""
    from ..mesh import Mesh
    from .signage import DrawnSurface, _drawn
    out, slabs, tops, deck_tops = Mesh(), Mesh(), Mesh(), Mesh()
    drawn = _drawn(roads, index) if roads else None
    pave = DrawnSurface(None, None, meshes=[pave_mesh]) if pave_mesh is not None and not pave_mesh.is_empty() else None
    surf = Surface(drawn, pave)
    m_embed = m_bed = m_deck = 0.0
    decks, tracks = [], []
    ends = {}
    for _, raw, _ in _tram_ways(ways):
        for q in (raw[0], raw[-1]):
            k = tuple(np.round(q, 1))
            ends[k] = ends.get(k, 0) + 1
    for gauge, raw, on_bridge in _tram_ways(ways):
        pts = R.resample(raw, STEP)
        if len(pts) < 3:
            continue
        g = np.array([ground(*p) for p in pts], dtype=object)
        have = np.array([v is not None for v in g])
        if have.sum() < 3:
            continue
        zg = np.array([float(v) if v is not None else np.nan for v in g])
        zg = np.where(have, zg, np.interp(np.arange(len(zg)), np.flatnonzero(have), zg[have]))
        left = _frame(pts)
        near = zg.copy()
        zdeck = None
        if on_bridge:
            # the level of a bridge: the surface model's bridge height, else the highest surface there
            # (side probes too: a tram between two carriageway decks)
            top = surf.height(pts, zg + 1e4)
            for off in (*GAP_PROBE, 4.5, 6.0, JOIN):
                for sg in (-1.0, 1.0):
                    t2 = surf.height(pts + left * sg * off, zg + 1e4)
                    top = np.where(np.isnan(top) | (t2 > top), t2, top)
            top = np.where(top > zg + BRIDGE_MIN, top, np.nan)
            if deck is not None:
                zs = np.array([deck(*p) for p in pts], float)
                zdeck = _med(np.where(zs > zg + BRIDGE_MIN, zs, np.nan), 6)
                near = np.where(np.isfinite(zdeck), zdeck, top)
                # The surface model has holes under and beside a new bridge (it shows the ground there):
                # a dip is filled from both sides, and a carriageway right
                # beside it at nearly that height is the deck it shares.
                f = np.isfinite(near)
                if f.any():
                    near = _nosag(near)
                    near = np.where(np.abs(np.nan_to_num(top - near, nan=99.0)) < 2.0, top, near)
            else:
                near = top
            # a bridge does not touch the ground halfway: samples without a height (a house beside it in
            # the surface model) take the level between their neighbours. Without that the Hardbrücke's
            # tram deck was interrupted for 14 m, its ends bent down, the rails lay on the square below.
            fin = np.isfinite(near)
            if fin.any():
                near = np.interp(np.arange(len(near)), np.flatnonzero(fin), near[fin])
                a, b = np.flatnonzero(fin)[[0, -1]]
                # (past the last known height only where the track goes on in another piece)
                known = np.arange(len(near))
                known = ((known >= a) | (ends[tuple(np.round(raw[0], 1))] > 1)) \
                    & ((known <= b) | (ends[tuple(np.round(raw[-1], 1))] > 1))
            else:
                near, known = zg, fin
        zc = surf.height(pts, near)
        street = np.isfinite(zc) & (np.abs(zc - near) < (1.5 if on_bridge else 0.8))
        street[1:-1] |= street[:-2] & street[2:]                  # (single samples between two ribbons)
        base = np.where(street, zc, near)
        base = np.where(np.isfinite(base), base, zg)
        # a bridge with no deck under the track: decks beside it give the height (between two carriageways),
        # else the surface model's bridge
        if on_bridge:
            need = ~street & have
            if need.any():
                side_z = []
                for off in GAP_PROBE:
                    for sg in (-1.0, 1.0):
                        side_z.append(surf.height(pts + left * sg * off, near))
                side_z = np.array(side_z)
                with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
                    __import__("warnings").simplefilter("ignore")
                    zside = np.nanmedian(np.where(np.abs(side_z - near) < 3.0, side_z, np.nan), axis=0)
                zraw = np.where(np.isfinite(zside), zside, np.where(known, near, np.nan))
                zfill = _nosag(_med(zraw, 6))
                build_deck = need & np.isfinite(zraw) & np.isfinite(zfill)
                if build_deck.sum() >= 4:
                    seg = build_deck[:-1] & build_deck[1:]
                    zf = R.smooth_1d(np.where(np.isfinite(zfill), zfill, near), 3.0)
                    decks.append((pts, left, zf, seg))
                    _deck(tops, pts, left, zf, seg, {sd: (np.full(len(pts), DECK_W / 2), zf, None) for sd in (1.0, -1.0)})
                    m_deck += float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)[seg]))
                    base = np.where(build_deck, zf, base)
                    street = street | build_deck
        tracks.append((pts, left, gauge, zg, base, street, have, on_bridge))
    # the decks first (every track's, so two tracks and the road beside them become one deck), then the
    # rails on top of them
    n_piers = 0
    decks = _level(decks)
    if decks:
        from . import bridges as B
        from . import validate as V
        below = V.Carriageways(roads or [], inset=-B.PIER_CLEAR)
        lines = B.RailIndex(B.rail_lines(ways))
        beside = Surface(drawn, pave)
        beside.parts.append(DrawnSurface(None, None, meshes=[tops]))
        for P, L, Z, S in decks:
            sides = _sides(P, L, Z, beside)
            _deck(pave_mesh, P, L, Z, S, sides)
            _deck(deck_tops, P, L, Z, S, sides)
            n_piers += _structure(slabs, P, L, Z, S, sides, ground, below, lines)
        surf = Surface(drawn, DrawnSurface(None, None, meshes=[pave_mesh]))
    for pts, left, gauge, zg, base, street, have, on_bridge in tracks:
        m_embed += _embed(out, pts, left, gauge, surf, base, street)
        # own track bed where there is no street (not on bridges: those got a deck or nothing)
        own = ~street & have & (not on_bridge)
        if own.sum() >= 3:
            zb = np.maximum(R.smooth_1d(zg, 4.0), zg - 0.08)
            seg = own[:-1] & own[1:]
            m_bed += _bed(out, pts, left, gauge, zb, zg, seg)
    if m_embed or m_bed or m_deck:
        log(f"Trams: {m_embed / 1000:.1f} km in the street, {m_bed / 1000:.1f} km on own track bed, "
            f"{m_deck / 1000:.2f} km of deck built for trams on bridges ({n_piers} piers)")
    return out, slabs, deck_tops
