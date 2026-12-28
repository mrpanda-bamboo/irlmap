"""Things along the streets that OSM maps and the scene did not draw yet: garden and retaining walls,
hedges, fences, bus shelters and hydrants.

  walls   barrier=wall / retaining_wall: stone or concrete, OSM height or 1.2 m (retaining 1.0 m),
          30 cm thick, with collision (1WALL_)
  hedges  barrier=hedge: 1.6 m high, 0.8 m wide, leafy, with collision
  fences  barrier=fence: posts every 2.5 m and a wire mesh (alpha tested), no collision
  shelters highway=bus_stop with shelter=yes: glass back and sides, metal roof, beside the kerb
  hydrants emergency=fire_hydrant (pillar): the red Swiss overground hydrant
  fuel    amenity=fuel (area or node): canopy (the station's building=roof outline if mapped), pump
          islands with pumps, light panels under the canopy; visual only (no refuelling)

Nothing stands on a carriageway: a barrier way is cut where it comes within CLEAR of a road edge
(OSM often draws a wall or fence across a driveway or the road it borders)."""

from __future__ import annotations

import numpy as np
from PIL import Image

from ..mesh import Mesh
from . import roads as R
from .roadside import _face, _post

WALL_H, RETAIN_H, WALL_T = 1.2, 1.0, 0.30
HEDGE_H, HEDGE_W = 1.6, 0.8
FENCE_H, FENCE_POST = 1.4, 2.5
CLEAR = 0.5           # m beyond a carriageway edge kept free
STEP = 2.0            # barrier ways resampled to this (they follow the terrain)
MAX_H = 4.0


def _height(tags, default):
    v = R._num(tags.get("height"))
    return float(np.clip(v, 0.4, MAX_H)) if v else default


def _free(roads, index, pts):
    """True where a point is at least CLEAR beyond every drawn carriageway edge."""
    ok = np.ones(len(pts), bool)
    if not len(pts):
        return ok
    lo, hi = pts.min(axis=0) - 20, pts.max(axis=0) + 20
    for ri, si in index.near(lo[0], lo[1], hi[0], hi[1]):
        r = roads[ri]
        if r.z is None or r.tunnel or (r.keep is not None and not (r.keep[si] or r.keep[si + 1])):
            continue
        _, dist, _ = R._project(pts, r.pts[si], r.pts[si + 1])
        ok &= dist > r.hw + CLEAR
    return ok


def _off_decks(p, z, decks, h=MAX_H):
    """Split a barrier run where it would stand on a bridge deck or in a tunnel mouth at its own level
    (a garden wall crossed the Rosengarten bridge deck in Zürich: the road index has no bridges)."""
    if decks is None or not decks:
        return [(p, z)]
    bad = decks.hits(p, z - 0.3, z + 1.4 * h)          # (_strip: top at most 1.4 h above the ground)
    return [(p[run], z[run]) for run in R._runs(~bad) if run.stop - run.start >= 2]


def _runs_of(way_pts, roads, index):
    """The way resampled to STEP, split into the stretches that keep off the roads."""
    p = R.resample(np.asarray(way_pts, float), STEP)
    if len(p) < 2:
        return []
    ok = _free(roads, index, p)
    return [p[run] for run in R._runs(ok) if run.stop - run.start >= 2]


def _ground(ground, pts):
    z = np.array([np.nan if (g := ground(x, y)) is None else float(g) for x, y in pts])
    return z


def _strip(mesh, mat, p, z, h, thick, tile=2.0):
    """A solid strip along p (a wall or hedge): both faces, the top and the two end caps. Its foot
    reaches 0.3 m into the ground (no gap on slopes). The top runs straight along the smoothed ground
    (it copied every bump of the terrain: walls looked wavy), never lower than 60 % of h."""
    d = np.gradient(p, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    n = np.column_stack([-d[:, 1], d[:, 0]]) * thick / 2
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    zs = R.smooth_1d(z, max(1.0, 4.0 / STEP)) if len(z) > 3 else z
    # never more than 1.4 h above the ground under it: along a steep bank (beside a bridge ramp) the
    # smoothed line stood metres above the ground, a green wall under the Hardbrücke ramp
    lo, top = z - 0.3, np.minimum(np.maximum(zs + h, z + 0.6 * h), z + 1.4 * h)
    h = float(np.max(top - z))
    for side in (1.0, -1.0):
        q = p + n * side
        for i in range(len(p) - 1):
            _face(mesh, mat, [(*q[i], lo[i]), (*q[i + 1], lo[i + 1]), (*q[i + 1], top[i + 1]), (*q[i], top[i])],
                  (n[i, 0] * side, n[i, 1] * side, 0.0),
                  [(s[i] / tile, 0), (s[i + 1] / tile, 0), (s[i + 1] / tile, (h + 0.3) / tile), (s[i] / tile, (h + 0.3) / tile)])
    for i in range(len(p) - 1):
        a, b, c, e = p[i] + n[i], p[i + 1] + n[i + 1], p[i + 1] - n[i + 1], p[i] - n[i]
        _face(mesh, mat, [(*a, top[i]), (*b, top[i + 1]), (*c, top[i + 1]), (*e, top[i])], (0, 0, 1),
              [(s[i] / tile, 0), (s[i + 1] / tile, 0), (s[i + 1] / tile, thick / tile), (s[i] / tile, thick / tile)])
    for i, sgn in ((0, -1.0), (len(p) - 1, 1.0)):
        a, b = p[i] + n[i], p[i] - n[i]
        _face(mesh, mat, [(*a, lo[i]), (*b, lo[i]), (*b, top[i]), (*a, top[i])], (d[i, 0] * sgn, d[i, 1] * sgn, 0.0),
              [(0, 0), (thick / tile, 0), (thick / tile, (h + 0.3) / tile), (0, (h + 0.3) / tile)])


def _fence(mesh, p, z, h):
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    d = np.gradient(p, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    n = np.column_stack([-d[:, 1], d[:, 0]])
    for i in range(len(p) - 1):   # the mesh: one double-sided panel (two faces) per segment
        for side in (1.0, -1.0):
            _face(mesh, "bw_fence", [(*p[i], z[i] - 0.05), (*p[i + 1], z[i + 1] - 0.05),
                                     (*p[i + 1], z[i + 1] + h), (*p[i], z[i] + h)],
                  (n[i, 0] * side, n[i, 1] * side, 0.0),
                  [(s[i] / FENCE_H, 0), (s[i + 1] / FENCE_H, 0), (s[i + 1] / FENCE_H, 1), (s[i] / FENCE_H, 1)])
    for at in np.arange(0.0, s[-1] + 1e-6, FENCE_POST):
        k = min(int(np.searchsorted(s, at)), len(p) - 1)
        _post(mesh, "rs_metal", p[k], d[k], n[k], z[k] - 0.3, z[k] + h + 0.05, 0.05)


def _railing(mesh, p, z, h):
    """Metal railing (Gelaender): posts every 1.5 m, a handrail on top and a middle rail."""
    from .roadside import _post as post
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    d = np.gradient(p, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    n = np.column_stack([-d[:, 1], d[:, 0]])
    for zz, t in ((h, 0.05), (h * 0.5, 0.03)):
        for i in range(len(p) - 1):
            for side in (1.0, -1.0):
                q0, q1 = p[i] + n[i] * side * t / 2, p[i + 1] + n[i + 1] * side * t / 2
                _face(mesh, "rs_metal", [(*q0, z[i] + zz - t), (*q1, z[i + 1] + zz - t), (*q1, z[i + 1] + zz), (*q0, z[i] + zz)],
                      (n[i, 0] * side, n[i, 1] * side, 0.0), [(0, 0), (1, 0), (1, 0.05), (0, 0.05)])
            _face(mesh, "rs_metal", [(*(p[i] - n[i] * t / 2), z[i] + zz), (*(p[i + 1] - n[i + 1] * t / 2), z[i + 1] + zz),
                                     (*(p[i + 1] + n[i + 1] * t / 2), z[i + 1] + zz), (*(p[i] + n[i] * t / 2), z[i] + zz)],
                  (0, 0, 1), [(0, 0), (1, 0), (1, 0.05), (0, 0.05)])
    for at in np.arange(0.0, s[-1] + 1e-6, 1.5):
        k = min(int(np.searchsorted(s, at)), len(p) - 1)
        post(mesh, "rs_metal", p[k], d[k], n[k], z[k] - 0.3, z[k] + h, 0.05)


def _is_stop(tags):
    return tags.get("highway") == "bus_stop" or (tags.get("public_transport") == "platform" and tags.get("bus") == "yes")


def drop_stop_huts(areas, nodes, near=12.0, max_area=20.0):
    """Remove small buildings (< max_area m2) within `near` m of a bus stop: the surveyed / mapped
    shelter of the stop. _shelter builds a level one behind the kerb instead (the surveyed model at
    Sagi had a roof sloping down into the lane: user feedback, round 17). Returns the number removed."""
    stops = [np.asarray(p, float) for _, t, p in nodes or [] if _is_stop(t) and t.get("shelter") != "no"]
    if not stops:
        return 0
    S = np.array(stops)
    keep, n = [], 0
    for a in areas:
        if "building" in a.tags and a.outers:
            ring = np.asarray(a.outers[0], float)
            if len(ring) >= 3:
                area = 0.5 * abs(np.dot(ring[:, 0], np.roll(ring[:, 1], -1)) - np.dot(ring[:, 1], np.roll(ring[:, 0], -1)))
                if area < max_area and np.linalg.norm(S - ring.mean(axis=0), axis=1).min() < near:
                    n += 1
                    continue
        keep.append(a)
    areas[:] = keep
    return n


def _shelter(mesh, roads, index, ground, p, force=False):
    """Bus shelter (Swiss standard: 4 m x 1.5 m, glass back and sides, flat metal roof) set back from
    the kerb of the nearest road, open towards it."""
    best = None
    for ri, si in index.near(p[0] - 12, p[1] - 12, p[0] + 12, p[1] + 12):
        r = roads[ri]
        if r.z is None or r.tunnel or r.bridge:
            continue
        t, dist, off = R._project(p[None], r.pts[si], r.pts[si + 1])
        if best is None or dist[0] - r.hw < best[0]:
            best = (dist[0] - r.hw, r, si, t[0], off[0])
    if best is None or best[0] > 10.0:
        return False
    _, r, si, t, off = best
    if not force and (r.urban is None or not r.urban[min(si, len(r.urban) - 1)]):
        return False      # (outside villages a stop is mostly just the pole with its sign)
    d = r.pts[si + 1] - r.pts[si]
    d /= max(np.linalg.norm(d), 1e-9)
    left = np.array([-d[1], d[0]])
    side = 1.0 if off > 0 else -1.0
    out = left * side                       # away from the road
    # behind the kerb: the carriageway as built (incl. widening around islands, bus bays), the
    # sidewalk on that side, then a little clearance (it stood in the bus lane at Sagi)
    fl = 0.0 if r.flare is None else float(r.flare[si] * (1 - t) + r.flare[si + 1] * t)
    walk = (getattr(r, "walks", {}) or {}).get(side, 0.0) or 0.0
    c = r.pts[si] + (r.pts[si + 1] - r.pts[si]) * t + out * (r.hw + fl + max(walk, 1.8) + 0.4)
    W, D, H = 4.0, 1.5, 2.4
    corners = [c - d * W / 2, c + d * W / 2, c + d * W / 2 + out * D, c - d * W / 2 + out * D]
    if not _free(roads, index, np.array(corners)).all():
        return False
    zs = [ground(*q) for q in corners]
    if any(z_ is None for z_ in zs):
        return False
    z0 = float(max(zs))
    if z0 - min(zs) > 1.2:
        return False          # (on the edge of a bank or wall)
    hut(mesh, c, d, out, float(min(zs)), z0)
    return True


def hut(mesh, c, d, out, zlow, z0, width=4.0, depth=1.5):
    """The shelter itself: front edge centred on c, open towards -out, on ground between zlow and z0."""
    W, D, H = width, depth, 2.4
    corners = [c - d * W / 2, c + d * W / 2, c + d * W / 2 + out * D, c - d * W / 2 + out * D]
    # floor slab (the stop stands on its own little platform, no gap to a sloping verge)
    _box(mesh, "irl_concrete", c + out * D / 2, d, out, W + 0.6, D + 0.6, zlow - 0.5, z0 + 0.08)
    z0 += 0.08
    back = (corners[3], corners[2])
    for a, b, nrm in ((back[0], back[1], -out), (corners[0], corners[3], -d), (corners[1], corners[2], d)):
        for sgn in (1.0, -1.0):          # glass, see-through (alpha blended), both sides
            _face(mesh, "bw_glass", [(*a, z0 + 0.12), (*b, z0 + 0.12), (*b, z0 + H - 0.08), (*a, z0 + H - 0.08)],
                  (nrm[0] * sgn, nrm[1] * sgn, 0.0), [(0, 0), (1, 0), (1, 1), (0, 1)])
        e = b - a
        L = float(np.linalg.norm(e))
        for zz in (z0 + 0.06, z0 + H - 0.04):   # frame rails along the bottom and the top
            _box(mesh, "rs_metal", (a + b) / 2, e / L, np.array([-e[1], e[0]]) / L, L, 0.05, zz - 0.05, zz + 0.05)
    for q in corners:
        _post(mesh, "rs_metal", q, d, out, z0 - 0.2, z0 + H, 0.08)
    # roof: a flat box overhanging towards the road
    _box(mesh, "rs_metal", c + out * (D / 2 - 0.1), d, out, W + 0.4, D + 0.8, z0 + H, z0 + H + 0.14)
    # bench along the back wall
    _box(mesh, "irl_d_wood", c + out * (D - 0.35), d, out, W * 0.55, 0.38, z0 + 0.42, z0 + 0.47)
    for sgn in (-1.0, 1.0):
        _box(mesh, "rs_metal", c + out * (D - 0.35) + d * sgn * W * 0.22, d, out, 0.05, 0.3, z0, z0 + 0.42)


def _box(mesh, mat, c, d, n, length, depth, z0, z1):
    """Closed box centred on c (xy), length along d, depth along n, from z0 to z1."""
    d, n = np.asarray(d, float), np.asarray(n, float)
    hl, hd = d * length / 2, n * depth / 2
    q = [c - hl - hd, c + hl - hd, c + hl + hd, c - hl + hd]
    for a, b in zip(q, q[1:] + q[:1]):
        m = (a + b) / 2 - c
        _face(mesh, mat, [(*a, z0), (*b, z0), (*b, z1), (*a, z1)], (m[0], m[1], 0.0),
              [(0, 0), (1, 0), (1, 1), (0, 1)])
    _face(mesh, mat, [(*p, z1) for p in q], (0, 0, 1), [(0, 0), (1, 0), (1, 1), (0, 1)])
    _face(mesh, mat, [(*p, z0) for p in q], (0, 0, -1), [(0, 0), (1, 0), (1, 1), (0, 1)])


def _hydrant(mesh, ground, p):
    z = ground(*p)
    if z is None:
        return False
    z = float(z)
    k = 8
    ang = np.linspace(0, 2 * np.pi, k + 1)
    for r0, z0, z1, mat in ((0.11, -0.2, 0.75, "bw_hydrant"), (0.13, 0.75, 0.85, "rs_metal")):
        ring = np.column_stack([np.cos(ang), np.sin(ang)]) * r0 + p
        for i in range(k):
            m = (ring[i] + ring[i + 1]) / 2 - p
            _face(mesh, mat, [(*ring[i], z + z0), (*ring[i + 1], z + z0), (*ring[i + 1], z + z1), (*ring[i], z + z1)],
                  (m[0], m[1], 0.0), [(i / k, 0), ((i + 1) / k, 0), ((i + 1) / k, 1), (i / k, 1)])
    top = np.column_stack([np.cos(ang[:-1]), np.sin(ang[:-1])]) * 0.13 + p
    for i in range(1, k - 1):
        mesh.add_tri("rs_metal", [(*top[0], z + 0.85), (*top[i], z + 0.85), (*top[i + 1], z + 0.85)], (0, 0, 1),
                     [(0, 0), (1, 0), (1, 1)])
    for sgn in (1.0, -1.0):      # the two outlets
        q = p + np.array([0.15 * sgn, 0.0])
        _post(mesh, "bw_hydrant", q, np.array([1.0, 0.0]), np.array([0.0, 1.0]), z + 0.45, z + 0.58, 0.1)
    return True


CANOPY_H = 4.8        # clear height under a petrol station canopy
CANOPY_T = 0.8        # fascia height


def _ring_area(ring):
    return 0.5 * abs(np.dot(ring[:, 0], np.roll(ring[:, 1], -1)) - np.dot(ring[:, 1], np.roll(ring[:, 0], -1)))


def _inside(p, ring):
    from .trees import points_in_polygon
    return bool(points_in_polygon(np.asarray(p, float)[None], ring)[0])


def _public_fuel(tags):
    """A petrol station a driver can use: not a company's private pump, not a railway fuel point."""
    if tags.get("access") in ("private", "no"):
        return False
    text = " ".join(tags.get(k, "") for k in ("note", "description", "fuel:railway")).lower()
    return not ("railway" in text or "eisenbahn" in text or tags.get("fuel:railway") == "yes")


def fuel_sites(areas, nodes):
    """Petrol stations: [(canopy ring or None, centre)] from amenity=fuel areas (their own outline is
    the canopy when tagged building=roof, else a building=roof inside them) and amenity=fuel nodes
    outside every such area."""
    from .signage import _min_rect  # noqa: F401
    roofs = [np.asarray(a.outers[0], float) for a in areas
             if a.tags.get("building") == "roof" and a.outers and len(a.outers[0]) >= 3]
    sites = []
    for a in areas:
        if a.tags.get("amenity") != "fuel" or not a.outers or len(a.outers[0]) < 3 or not _public_fuel(a.tags):
            continue
        ring = np.asarray(a.outers[0], float)
        if np.allclose(ring[0], ring[-1]):
            ring = ring[:-1]
        if a.tags.get("building") == "roof":
            sites.append((ring, ring.mean(axis=0)))
            continue
        inner = [r for r in roofs if _inside(r.mean(axis=0), ring)]
        sites.append((max(inner, key=_ring_area) if inner else None, ring.mean(axis=0)))
    for _, tags, p in nodes or []:
        if tags.get("amenity") != "fuel" or not _public_fuel(tags):
            continue
        p = np.asarray(p, float)
        if any(np.linalg.norm(p - c) < 40 for _, c in sites):
            continue
        near = [r for r in roofs if np.linalg.norm(r.mean(axis=0) - p) < 25]
        sites.append((min(near, key=lambda r: np.linalg.norm(r.mean(axis=0) - p)) if near else None, p))
    return sites


CANOPY_CLEAR = 0.4    # m the canopy keeps from house walls
CANOPY_SHIFT = 3.0    # m it may move away from a house before it is made smaller


def canopy_fit(c, u, v, hu, hv, houses, clear=CANOPY_CLEAR):
    """Move, then shrink, a canopy rectangle (centre c, unit axes u/v, half sizes hu/hv) until no part of
    it (plus `clear`) lies in a house footprint. Returns (c, hu, hv) or None when it would get smaller
    than 3 x 2.5 m (half sizes) - then there is no room for one."""
    from .trees import points_in_polygon
    c = np.asarray(c, float)
    near = []
    for h in houses or ():
        h = np.asarray(h, float)
        if len(h) >= 3 and np.linalg.norm(h.mean(axis=0) - c) < 60:
            near.append(h)
    if not near:
        return c, hu, hv
    moved = 0.0
    for _ in range(60):
        gu = np.linspace(-hu - clear, hu + clear, max(int(2 * (hu + clear) / 0.5) + 1, 2))
        gv = np.linspace(-hv - clear, hv + clear, max(int(2 * (hv + clear) / 0.5) + 1, 2))
        pts = c + gu[:, None, None] * u + gv[None, :, None] * v
        pts = pts.reshape(-1, 2)
        hit = np.zeros(len(pts), bool)
        for h in near:
            hit |= points_in_polygon(pts, h)
        if not hit.any():
            return c, hu, hv
        if moved < CANOPY_SHIFT:
            away = c - pts[hit].mean(axis=0)
            nrm = float(np.linalg.norm(away))
            if nrm > 1e-6:
                c = c + away / nrm * 0.5
                moved += 0.5
                continue
        hu, hv = hu * 0.92, hv * 0.92
        if hu < 3.0 or hv < 2.5:
            return None
    return None


FUEL_REACH, FUEL_STEP, FUEL_SLOPE = 35.0, 2.0, 2.0   # m to a road, height to it, height over the site


def reachable(roads, index, c, z, reach=FUEL_REACH, step=FUEL_STEP):
    """True when a built road on the ground (no bridge, no tunnel) passes within reach of c with its
    surface within step of height z: a car can drive in. (Zürich-West had a big petrol station on a
    hill top where no road led.)"""
    for ri, si in index.near(c[0] - reach, c[1] - reach, c[0] + reach, c[1] + reach):
        r = roads[ri]
        if r.z is None or r.bridge or r.tunnel or r.kind in ("footway", "path", "cycleway", "steps", "track"):
            continue
        if r.keep is not None and not (r.keep[si] or r.keep[si + 1]):
            continue
        t, dist, _ = R._project(np.asarray(c, float)[None], r.pts[si], r.pts[si + 1])
        if dist[0] < reach and abs(float(r.z[si] * (1 - t[0]) + r.z[si + 1] * t[0]) - z) < step:
            return True
    return False


def _surveyed_canopy(roofs3d, c, z_ground):
    """Height of a flat swissBUILDINGS3D roof 2.5-8 m above the ground over point c (the station's
    real canopy, often part of the shop's model), None if there is none."""
    for ring, z in roofs3d or ():
        if z_ground + 2.5 <= z <= z_ground + 8.0 and _inside(c, ring):
            return z
    return None


def _fuel_station(mesh, roads, index, ground, ring, centre, pumps=None, houses=None, roofs3d=None):
    """Canopy (flat roof with fascia, light panels underneath) on posts over pump islands. houses:
    building footprints the canopy must stay out of (canopy_fit). roofs3d: [(ring, z)] flat low roofs
    of the 3D building model: where the real canopy is modelled, only islands, pumps and posts are added
    under it (a second roof 0.9 m above it clipped through the neighbouring house)."""
    from .signage import _min_rect
    if ring is not None and 30.0 <= _ring_area(ring) <= 900.0:
        c, u, v, hu, hv = _min_rect(ring)
    else:                                   # no canopy mapped: a standard 14 x 9 m one at the site,
        best = None                         # its long side along the nearest road
        for ri, si in index.near(centre[0] - 40, centre[1] - 40, centre[0] + 40, centre[1] + 40):
            r = roads[ri]
            if r.z is None:
                continue
            _, dist, _ = R._project(centre[None], r.pts[si], r.pts[si + 1])
            if best is None or dist[0] < best[0]:
                best = (dist[0], r.pts[si + 1] - r.pts[si])
        u = best[1] / max(np.linalg.norm(best[1]), 1e-9) if best is not None else np.array([1.0, 0.0])
        v = np.array([-u[1], u[0]])
        c, hu, hv = np.asarray(centre, float), 7.0, 4.5
    zg = ground(*c)
    real = _surveyed_canopy(roofs3d, c, float(zg)) if zg is not None else None
    if real is None:
        fit = canopy_fit(c, u, v, hu, hv, houses)
        if fit is None:
            return False
        c, hu, hv = fit
    corners = np.array([c + u * su * hu + v * sv * hv for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    if not _free(roads, index, np.vstack([corners * 0.5 + c * 0.5, c[None]])).all():
        return False                        # (the outline lies over a road: leave it)
    zs = [ground(*q) for q in corners] + [ground(*c)]
    if any(z_ is None for z_ in zs):
        return False
    if not reachable(roads, index, c, float(zs[-1])) or max(zs) - min(zs) > FUEL_SLOPE:
        return False                        # (a station on a slope or out of reach of every road)
    z0 = float(max(zs)) + 0.03
    zc = z0 + CANOPY_H if real is None else real
    if real is None:
        _box(mesh, "fs_canopy", c, u, v, 2 * hu, 2 * hv, zc, zc + CANOPY_T)
    # light panels under the canopy, in two rows along it
    for sv in (-0.5, 0.5):
        for k in range(max(int(hu * 2 / 3.0), 1)):
            pc = c + v * sv * hv + u * (-hu + 1.5 + k * 3.0)
            q = [pc - u * 0.6 - v * 0.3, pc + u * 0.6 - v * 0.3, pc + u * 0.6 + v * 0.3, pc - u * 0.6 + v * 0.3]
            _face(mesh, "fs_light", [(*p, zc - 0.01) for p in q], (0, 0, -1), [(0, 0), (1, 0), (1, 1), (0, 1)])
    # pump islands along the long axis, a post and two pumps on each
    n = max(1, min(4, int(round(2 * hu / 6.0))))
    for k in range(n):
        pc = c + u * ((k + 0.5) * 2 * hu / n - hu)
        if not _free(roads, index, pc[None])[0]:
            continue
        zi = float(ground(*pc) or z0)
        _box(mesh, "irl_concrete", pc, v, u, min(2 * hv - 1.0, 5.0), 1.1, zi - 0.3, zi + 0.18)
        _box(mesh, "rs_metal", pc, u, v, 0.3, 0.3, zi + 0.18, zc)
        for sv in (-1.0, 1.0):
            _box(mesh, "fs_pump", pc + v * sv * 1.3, v, u, 0.9, 0.5, zi + 0.18, zi + 2.0)
            if pumps is not None:          # refuel spots for the in-game HUD (data/irlmap_fuel.json)
                q = pc + v * sv * 1.3
                pumps.append((float(q[0]), float(q[1]), zi + 0.18))
    return True


def _beside_walls(p, z, tris, near=1.6):
    """Pieces (points, heights) of a mapped wall that do not run along a retaining wall already built there: the two
    stood in each other, half of the small one sticking out of the big one's face."""
    if tris is None or not len(tris):
        return [(p, z)]
    lo, hi = p.min(axis=0) - near, p.max(axis=0) + near
    t = tris[((tris[..., :2].max(axis=1) >= lo) & (tris[..., :2].min(axis=1) <= hi)).all(axis=1)][..., :2]
    if not len(t):
        return [(p, z)]
    a, b = np.concatenate([t[:, 0], t[:, 1], t[:, 2]]), np.concatenate([t[:, 1], t[:, 2], t[:, 0]])
    d = np.full(len(p), np.inf)
    ab = b - a
    ll = np.maximum((ab ** 2).sum(axis=1), 1e-9)
    for i, q in enumerate(p):
        u = np.clip(((q - a) * ab).sum(axis=1) / ll, 0, 1)
        d[i] = np.hypot(*(a + u[:, None] * ab - q).T).min()
    keep = np.r_[False, d > near, False]
    e = np.flatnonzero(keep[1:] != keep[:-1]).reshape(-1, 2)
    return [(p[i:j], z[i:j]) for i, j in e if j - i >= 3]


def _split(p, z, ok):
    e = np.flatnonzero(np.diff(np.r_[0, np.asarray(ok, int), 0])).reshape(-1, 2)
    return [(p[i:j], z[i:j]) for i, j in e if j - i >= 2]


def _off_rails(p, z, rails, room=2.2):
    """The pieces of a line that keep off every track (walls stood across the rails)."""
    if not len(rails):
        return [(p, z)]
    lo, hi = p.min(axis=0) - room, p.max(axis=0) + room
    t = rails[((rails >= lo) & (rails <= hi)).all(axis=1)]
    if not len(t):
        return [(p, z)]
    return _split(p, z, np.hypot(*(p[:, None] - t[None]).transpose(2, 0, 1)).min(axis=1) > room)


def _with_reason(p, z, kind, ground, paved_at, beside=1.6, step=0.45, paving=None):
    """A mapped wall stands where it holds up ground or bounds a garden. On an even paved square a line in the map is
    mostly the edge of a stair or a ramp the model does not have: walls crossed each other round a bus stop.
    paving: the drawn paving (.height(points, near)): what counts is the square as built, not the terrain under it."""
    d = np.gradient(p, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    n = np.column_stack([-d[:, 1], d[:, 0]]) * beside
    a, b = p + n, p - n
    za, zb = _ground(ground, a), _ground(ground, b)
    if paving is not None:
        for q, zq in ((a, za), (b, zb)):
            top = np.asarray(paving.height(q, near=np.nan_to_num(zq)), float)
            zq[np.isfinite(top)] = top[np.isfinite(top)]
    dz = np.abs(za - zb)
    ok = ~(dz < step)
    if kind == "wall":
        both = np.zeros(len(p), bool) if paved_at is None else paved_at(*a.T) & paved_at(*b.T)
        ok |= ~both
    # (short interruptions stay closed, single posts of a wall are left out)
    for r in R._runs(~ok):
        if r.start > 0 and r.stop < len(ok) and r.stop - r.start <= 2:
            ok[r] = True
    for r in R._runs(ok):
        if r.stop - r.start < 3 and not ok.all():
            ok[r] = False
    return _split(p, z, ok)


def build(ways, nodes, roads, index, ground, log=print, areas=(), pumps=None, houses=None, roofs3d=None, built_walls=None,
          paved_at=None, paving=None):
    """pumps: optional list that receives (x, y, z) of every fuel pump built. houses: building
    footprints (petrol station canopies keep clear of them)."""
    from . import validate
    mesh = Mesh()
    walls = hedges = fences = 0.0
    decks = None
    rails = [R.resample(np.asarray(w.pts, float), 1.0) for w in ways
             if w.tags.get("railway") in ("rail", "tram", "light_rail", "narrow_gauge") and len(w.pts) > 1
             and w.tags.get("tunnel") in (None, "no")]
    rails = np.concatenate(rails) if rails else np.zeros((0, 2))
    for w in ways:
        b = w.tags.get("barrier")
        if b not in ("wall", "retaining_wall", "hedge", "fence", "handrail") or len(w.pts) < 2:
            continue
        if decks is None:      # bridges and tunnels: not in the ground road index that _free uses
            decks = validate.Carriageways(roads, [ri for ri, r in enumerate(roads) if r.bridge and r.z is not None
                                                  and len(r.pts) > 1], inset=-CLEAR)
        hb = _height(w.tags, {"hedge": HEDGE_H, "handrail": 1.0, "fence": FENCE_H,
                              "retaining_wall": RETAIN_H}.get(b, WALL_H))
        for p0 in _runs_of(w.pts, roads, index):
            z0 = _ground(ground, p0)
            if np.isnan(z0).any():
                continue
            pieces = [q for p, z in _off_decks(p0, z0, decks, hb) for q in _off_rails(p, z, rails)]
            if b in ("wall", "retaining_wall"):
                pieces = [q for p, z in pieces for q in _with_reason(p, z, b, ground, paved_at, paving=paving)]
            if b in ("wall", "retaining_wall"):
                pieces = [q for p, z in pieces for q in _beside_walls(p, z, built_walls)]
            for p, z in pieces:
                length = float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))
                if b == "hedge":
                    _strip(mesh, "bw_hedge", p, z, _height(w.tags, HEDGE_H), HEDGE_W, tile=1.5)
                    hedges += length
                elif b == "handrail":
                    _railing(mesh, p, z, _height(w.tags, 1.0))
                    fences += length
                elif b == "fence":
                    _fence(mesh, p, z, _height(w.tags, FENCE_H))
                    fences += length
                else:
                    _strip(mesh, "bw_wall", p, z, _height(w.tags, RETAIN_H if b == "retaining_wall" else WALL_H), WALL_T)
                    walls += length
    shelters = hydrants = 0
    built = []       # (a stop is often mapped twice: the stop position and the platform)
    for nid, tags, p in nodes or []:
        p = np.asarray(p, float)
        if _is_stop(tags) and tags.get("shelter") != "no" and not any(np.linalg.norm(p - q) < 30 for q in built):
            if _shelter(mesh, roads, index, ground, p, force=tags.get("shelter") == "yes"):
                shelters += 1
                built.append(p)
        elif tags.get("emergency") == "fire_hydrant" and tags.get("fire_hydrant:type", "pillar") == "pillar":
            hydrants += bool(_free(roads, index, p[None])[0]) and _hydrant(mesh, ground, p)
    fuel = sum(bool(_fuel_station(mesh, roads, index, ground, ring, c, pumps, houses, roofs3d))
               for ring, c in fuel_sites(areas, nodes))
    log(f"Barriers: {walls / 1000:.2f} km walls, {hedges / 1000:.2f} km hedges, {fences / 1000:.2f} km fences, "
        f"{shelters} bus shelters, {hydrants} hydrants, {fuel} petrol stations")
    return mesh


# -- textures ------------------------------------------------------------------------------------
def canopy_texture() -> Image.Image:
    """Canopy fascia: white with a red band (no brand)."""
    img = Image.new("RGB", (64, 256), (236, 236, 232))
    img.paste((190, 30, 36), (0, 150, 64, 200))
    return img


def pump_texture() -> Image.Image:
    """Fuel pump: red head, display with litres and price, grade buttons, two nozzles with hoses, dark foot.
    Drawn upright and turned by 180 degrees at the end: v = 0 (the foot) is the first row, and u runs from right to left on the box."""
    from PIL import ImageDraw, ImageFont
    w, h = 512, 1024
    k = 2                                    # (drawn twice as big: smooth edges)
    img = Image.new("RGB", (w * k, h * k), (226, 227, 224))
    d = ImageDraw.Draw(img)

    def font(size):
        for name in ("seguisb.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"):
            try:
                return ImageFont.truetype(name, size * k)
            except OSError:
                pass
        return ImageFont.load_default()

    def rect(x0, y0, x1, y1, fill, r=0, line=None):
        d.rounded_rectangle([x0 * k, y0 * k, x1 * k, y1 * k], r * k, fill=fill, outline=line, width=3 * k if line else 1)

    def text(x, y, t, size, fill, anchor="mm"):
        d.text((x * k, y * k), t, font=font(size), fill=fill, anchor=anchor)

    rect(0, 0, w, 150, (196, 28, 34))
    rect(0, 150, w, 160, (244, 244, 242))
    text(w / 2, 78, "FUEL", 96, (250, 250, 248))
    rect(56, 200, 456, 420, (24, 27, 32), 14, (150, 152, 154))
    for y, t, unit in ((262, "42.60", "L"), (356, "75.80", "CHF")):
        rect(84, y - 40, 352, y + 40, (176, 196, 172), 6)
        text(338, y, t, 66, (22, 30, 24), "rm")
        text(404, y, unit, 34, (232, 234, 232))
    for q, (colour, t) in enumerate((((32, 132, 70), "95"), ((36, 92, 168), "98"), ((26, 26, 28), "D"))):
        x = 84 + q * 124
        rect(x, 452, x + 96, 520, colour, 12)
        text(x + 48, 486, t, 44, (250, 250, 250))
    for x0, colour in ((60, (32, 132, 70)), (276, (26, 26, 28))):
        rect(x0, 556, x0 + 176, 800, (92, 95, 99), 16, (62, 64, 68))
        d.arc([(x0 + 24) * k, 690 * k, (x0 + 152) * k, 900 * k], 0, 180, fill=(20, 20, 22), width=14 * k)      # hose
        d.line([((x0 + 145) * k, 795 * k), ((x0 + 145) * k, 600 * k)], fill=(20, 20, 22), width=14 * k)
        d.line([((x0 + 31) * k, 795 * k), ((x0 + 31) * k, 716 * k)], fill=(20, 20, 22), width=14 * k)
        rect(x0 + 18, 640, x0 + 62, 740, colour, 12)                                                            # nozzle
        d.line([((x0 + 40) * k, 650 * k), ((x0 + 96) * k, 596 * k)], fill=(196, 199, 202), width=16 * k)
        rect(x0 + 34, 622, x0 + 76, 664, colour, 10)
    rect(0, 930, w, h, (58, 60, 64))
    d.rectangle([0, 0, 8 * k, h * k], fill=(188, 189, 188))       # edges of the housing
    d.rectangle([(w - 8) * k, 0, w * k, h * k], fill=(188, 189, 188))
    return img.resize((w, h), Image.LANCZOS).transpose(Image.ROTATE_180)


def fence_texture(size=256) -> Image.Image:
    """Chain-link mesh (diamonds of 6 cm wire spacing over a 1.4 m panel) with a top rail, RGBA."""
    a = np.zeros((size, size, 4), np.uint8)
    yy, xx = np.mgrid[0:size, 0:size]
    per = size / 12
    diag = (np.abs(((xx + yy) % per) - per / 2) < 0.9) | (np.abs(((xx - yy) % per) - per / 2) < 0.9)
    a[diag] = (120, 124, 120, 255)
    a[:6] = (90, 94, 92, 255)               # top rail (v = 1 is row 0)
    return Image.fromarray(a, "RGBA")


def hedge_texture(size=512, seed=91) -> Image.Image:
    from .. import textures as tex
    n = tex.fbm((size, size), 32, 4, seed)
    leaves = tex.fbm((size, size), 96, 2, seed + 1)
    g = 0.16 + 0.16 * n + 0.10 * (leaves > 0.55) - 0.08 * (leaves < 0.3)
    return tex.rgb(np.dstack([g * 0.55, g, g * 0.42]))


def wall_texture(size=512, seed=92) -> Image.Image:
    """Natural stone garden wall: irregular blocks with darker joints."""
    from .. import textures as tex
    rng = np.random.default_rng(seed)
    base = 0.50 + 0.08 * (tex.fbm((size, size), 24, 4, seed) - 0.5)
    img = np.dstack([base * 1.02, base, base * 0.94])
    rows = np.cumsum(rng.uniform(0.18, 0.3, 8)) * size / 2
    joint = np.zeros((size, size), bool)
    y0 = 0
    for y1 in list(rows.astype(int)) + [size]:
        y1 = min(y1, size)
        joint[max(0, y1 - 3):y1] = True
        x = rng.uniform(0, 60)
        while x < size:
            joint[y0:y1, int(x):int(x) + 3] = True
            x += rng.uniform(50, 140)
        tint = rng.uniform(0.9, 1.08)
        img[y0:y1] *= tint
        y0 = y1
    img[joint] *= 0.55
    return tex.rgb(np.clip(img, 0, 1))


EDGE_INSET = 4.0      # m inside the map edge where a road that leaves the map is closed
EDGE_BLOCK = (0.9, 0.6)   # height, depth of the closing concrete blocks
EDGE_AHEAD = 8.0      # m: a road end with no map this far ahead of it runs off the edge


def edge_closures(roads, region, log=print):
    """Concrete blocks across every road where it leaves the map: area tracks used to end in a
    drop-off into nothing at ~30 streets (the car fell off the world). Collision via irl_concrete."""
    mesh = Mesh()
    n = 0
    for r in roads:
        if r.z is None or r.tunnel or len(r.pts) < 3:
            continue
        inside = np.asarray(region.contains(r.pts[:, 0], r.pts[:, 1]), bool)
        if not inside.any():
            continue
        shown = R.drawn(r)
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(r.pts, axis=0), axis=1))]
        exits = [(k, 1 if inside[k] else -1) for k in np.flatnonzero(inside[:-1] != inside[1:])]
        # ways are clipped at the map: a road that just ENDS near the edge with the map edge straight ahead
        for end, sgn in ((0, -1), (len(r.pts) - 1, 1)):
            if not inside[end] or not shown[end]:
                continue
            nb = end - sgn
            d = r.pts[end] - r.pts[nb]
            d = d / max(np.linalg.norm(d), 1e-9)
            ahead = r.pts[end] + d * EDGE_AHEAD
            if not bool(region.contains(ahead[0], ahead[1])):
                exits.append((end, 0))
        for k, out_dir in exits:
            if out_dir == 0:                          # an end at the edge
                edge, out_dir = k, (1 if k > 0 else -1)
            else:
                edge = k if inside[k] else k + 1      # last inside point
            target = s[edge] - out_dir * EDGE_INSET
            i = int(np.clip(np.searchsorted(s, target), 0, len(s) - 1))
            if not shown[i] or not inside[i]:
                continue
            j = min(i + 1, len(r.pts) - 1) if i + 1 < len(r.pts) else i - 1
            d = r.pts[j] - r.pts[i] if j > i else r.pts[i] - r.pts[j]
            d = d / max(np.linalg.norm(d), 1e-9)
            nrm = np.array([-d[1], d[0]])
            fl = float(r.flare[i]) if r.flare is not None else 0.0
            width = 2 * (r.hw + fl) + 1.0
            z = float(r.z[i])
            h, depth = EDGE_BLOCK
            _box(mesh, "irl_concrete", r.pts[i], nrm, d, width, depth, z - 0.3, z + h)
            n += 1
    if n:
        log(f"Map edge: {n} roads closed with concrete blocks")
    return mesh
