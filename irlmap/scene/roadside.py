"""Roadside: verges, guard rails and delineator posts outside villages; kerbs and sidewalks in them.

* Verge: a strip of compacted gravel turning into grass (alpha-frayed into the aerial photo),
  draped on the final terrain on both sides of paved roads. It replaces the aerial photo, which
  smears badly at the grazing angles seen from the driver's seat.
* Guard rails where the ground falls away steeply next to a road on the route.
* Delineator posts (Swiss style: white with a black band and reflectors) every 50 m.
* Nothing is placed on paved areas (parking lots, forecourts) or on another road.
* Sidewalk: granite kerb (12 cm) and an asphalt footway on the sides of village streets that have
  one (OSM sidewalk=*, otherwise main roads through built-up areas). It narrows where houses
  stand close and stops at junctions, on steep cross slopes and where another road is.

Nothing outside villages is placed at junctions or on bridges.
"""

from __future__ import annotations

import numpy as np

from ..mesh import Mesh
from . import bridges, roads as R, validate

VERGE = (0.15, 0.9)       # from / to (m) beyond the carriageway edge (narrow: it is not the photo grass)
VERGE_LIFT = 0.05         # above the terrain
VERGE_MIN = 25.0          # shortest verge piece (m)
VILLAGE = 14.0            # a building this close to the road: built-up area, no verge or posts
RAIL_OFF = 0.55           # guard rail beyond the edge
RAIL_DROP = 1.6           # ground this far below the road 3 m beside it -> guard rail
POST_EVERY = 50.0
KERB = 0.12               # kerb height above the road edge
KERB_LOW = 0.03           # lowered kerb where a driveway crosses the footway
KERB_W = 0.15             # granite kerb stone width
KERB_RAMP = 0.24          # the kerb face is slanted: its foot lies this far out on the road (user feedback: touching a
                          # vertical 12 cm face at speed threw the car like a wall; a slanted kerb is mounted)
WALK = 1.8                # sidewalk width (narrower where houses are closer)
WALK_MIN = 1.0
WALK_PRIO = 6             # untagged roads from this priority up get sidewalks in villages


def _face(mesh, mat, pts, want, uv):
    a, b, c = (np.asarray(p, float) for p in pts[:3])
    n = np.cross(b - a, c - a)
    if np.dot(n, want) < 0:
        pts, uv, n = pts[::-1], uv[::-1], -n
    mesh.add_quad(mat, pts, tuple(n / max(np.linalg.norm(n), 1e-9)), uv)


def _building_grid(rings, cell=8.0, step=0.75):
    pts = [p for ring in rings for p in R.resample(np.vstack([ring, ring[:1]]), step)]
    grid = {}
    for p in pts:
        grid.setdefault((int(p[0] // cell), int(p[1] // cell)), []).append(p)
    return {k: np.array(v) for k, v in grid.items()}, cell


def _nearest_building(pts, grid, cell, reach):
    """Distance from each point to the nearest building wall sample (inf beyond reach).
    Points are handled per grid cell, so each cell's neighbourhood is gathered only once."""
    out = np.full(len(pts), np.inf)
    k = int(np.ceil(reach / cell))
    keys = np.floor(pts / cell).astype(int)
    groups = {}
    for i, key in enumerate(map(tuple, keys)):
        groups.setdefault(key, []).append(i)
    for (cx, cy), ids in groups.items():
        cand = [grid[c] for c in ((cx + dx, cy + dy) for dx in range(-k, k + 1) for dy in range(-k, k + 1))
                if c in grid]
        if not cand:
            continue
        cand = np.concatenate(cand)
        q = pts[ids]
        out[ids] = np.sqrt(((q[:, None, :] - cand[None, :, :]) ** 2).sum(-1).min(axis=1))
    out[out > reach] = np.inf
    return out


def _covered(roads, index, ri, pts, margin=0.4, min_prio=0):
    """Points that lie on another road's carriageway (junctions, parallel roads); only roads of
    priority min_prio and up count."""
    out = np.zeros(len(pts), bool)
    for c0 in range(0, len(pts), 64):
        sub = pts[c0:c0 + 64]
        lo, hi = sub.min(axis=0), sub.max(axis=0)
        pairs = [(oj, si) for oj, si in index.near(lo[0] - 2, lo[1] - 2, hi[0] + 2, hi[1] + 2)
                 if oj != ri and roads[oj].priority >= min_prio and (roads[oj].keep[si] or roads[oj].keep[si + 1])]
        if pairs:
            out[c0:c0 + 64] = R.within_carriageway(roads, pairs, sub, margin)
    return out


def _heights(ground, pts):
    """Terrain heights at pts; NaN where there is no terrain."""
    return np.array([np.nan if v is None else float(v) for v in (ground(x, y) for x, y in pts)])


def _min_filter(a, half):
    out = a.copy()
    for k in range(1, half + 1):
        out[k:] = np.minimum(out[k:], a[:-k])
        out[:-k] = np.minimum(out[:-k], a[k:])
    return out


class Tracks:
    """Where trams run: a footway laid over the rails hid them under a kerb. Two sets: on bridges, on the ground."""

    def __init__(self, ways):
        from . import tracks as K
        self.cells = {True: {}, False: {}}
        for w in ways:
            if K.usable(w) and K.in_street(w):
                c = self.cells[K.on_bridge(w)]
                for p in R.resample(np.asarray(w.pts, float), 1.0):
                    c.setdefault((int(p[0] // 4), int(p[1] // 4)), []).append(p)

    def near(self, pts, bridge, room=1.35):
        """True where a track axis lies within room of a point."""
        c, out = self.cells[bridge], np.zeros(len(pts), bool)
        for i, p in enumerate(pts) if c else ():
            x, y = int(p[0] // 4), int(p[1] // 4)
            q = [v for a in (-1, 0, 1) for b in (-1, 0, 1) for v in c.get((x + a, y + b), ())]
            out[i] = bool(q) and np.hypot(*(np.array(q) - p).T).min() < room
        return out

    def across(self, a, b, bridge):
        """True where a track runs over the strip from points a to b."""
        n = max(int(np.ceil(np.linalg.norm(b - a, axis=1).max(initial=0.0) / 0.9)), 1)
        return np.logical_or.reduce([self.near(a + (b - a) * f, bridge) for f in np.linspace(0, 1, n + 1)])


def _wants_walk(r, side):
    """side: +1 left, -1 right of the travel direction."""
    if r.sidewalk:
        return r.sidewalk == "both" or r.sidewalk == ("left" if side > 0 else "right")
    return (r.priority >= WALK_PRIO and not r.oneway) or (r.on_route and r.priority >= 4)


def build(roads, index, ground, building_rings, paved=None, log=print, osm_ways=()) -> Mesh:
    """ground(x, y) -> height of the final terrain mesh (None outside); paved.at(x, y) -> bool.
    osm_ways: OSM ways; where OSM maps guard rails (barrier=guard_rail) those are built where they
    really are (mesh.osm_rails, see guardrails)."""
    mesh = Mesh()
    on_paved = paved.at if paved is not None else (lambda x, y: np.zeros(len(np.atleast_1d(x)), bool))
    grid, cell = _building_grid(building_rings)
    verge_m = posts = walk_m = 0
    rails_osm = [w for w in osm_ways if w.tags.get("barrier") == "guard_rail" and len(w.pts) >= 2]
    mesh.osm_rails = _osm_rails(roads, index, rails_osm, ground)      # (built with the others: guardrails.build)
    bix = [k for k, o in enumerate(roads) if o.bridge and not o.tunnel and o.z is not None and len(o.pts) > 1]
    decks = validate.Carriageways(roads, bix, inset=0.0) if bix else None
    trams = Tracks(osm_ways)
    ends = []                      # open ends of the footways: joined round the corner or ramped down
    for ri, r in enumerate(roads):
        r.walks = {}
        if r.bridge and not r.tunnel and r.z is not None and r.surface == "asphalt" and len(r.pts) >= 4:
            walk_m += _deck_walks(mesh, roads, index, ri, r, grid, cell, decks, trams)
        if r.bridge or r.ring or r.z is None or r.surface != "asphalt" or r.priority < 2 or len(r.pts) < 8:
            continue
        d = r.dirs()
        left = np.column_stack([-d[:, 1], d[:, 0]])
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(r.pts, axis=0), axis=1))])
        village = np.isfinite(_nearest_building(r.pts, grid, cell, VILLAGE + r.hw))
        flare = r.flare if r.flare is not None else np.zeros(len(r.pts))
        keep = r.keep if r.keep is not None else np.ones(len(r.pts), bool)
        if r.paved is not None:
            keep = keep & ~r.paved
        ok = keep & ~village & (flare < 0.05)
        # (a few barns on a pass road are no village; a mapped footway is built anywhere)
        town = r.urban if r.urban is not None and len(r.urban) == len(r.pts) and not r.sidewalk else np.ones(len(r.pts), bool)
        for side in (-1.0, 1.0):
            out = side * left
            edge_z = R.section(roads, index, ri, np.arange(len(r.pts)), np.array([side]))[1][:, 0]
            if _wants_walk(r, side):
                walk_m += _sidewalk(mesh, roads, index, ri, r, out, d, s, edge_z, keep & town, ground, grid, cell, ends, trams)
            offs = r.hw + np.array([VERGE[0], 0.5 * (VERGE[0] + VERGE[1]), VERGE[1]])
            ring = r.pts[:, None, :] + out[:, None, :] * offs[None, :, None]       # (n, 3, 2)
            flat = ring.reshape(-1, 2)
            bad = (_covered(roads, index, ri, flat, margin=0.6) | on_paved(flat[:, 0], flat[:, 1])).reshape(-1, 3)
            bad = bad.any(axis=1) | ~ok
            zg = _heights(ground, flat).reshape(-1, 3)
            bad |= np.isnan(zg).any(axis=1)
            z = np.nan_to_num(zg) + VERGE_LIFT
            z[:, 0] = np.minimum(z[:, 0], edge_z - 0.01)          # never above the road edge
            seg = ~bad[:-1] & ~bad[1:]
            for run in R._runs(seg):                               # no short scraps between houses
                if (run.stop - run.start) * R.STEP < VERGE_MIN:
                    seg[run] = False
            for i in np.flatnonzero(seg):
                for k in range(2):
                    pts = [(*ring[i, k], z[i, k]), (*ring[i + 1, k], z[i + 1, k]),
                           (*ring[i + 1, k + 1], z[i + 1, k + 1]), (*ring[i, k + 1], z[i, k + 1])]
                    uv = [(k * 0.5, s[i] / 4), (k * 0.5, s[i + 1] / 4), (k * 0.5 + 0.5, s[i + 1] / 4),
                          (k * 0.5 + 0.5, s[i] / 4)]
                    _face(mesh, "rs_verge", pts, (0, 0, 1), uv)
                verge_m += 1
            # Delineator posts (on both sides, staggered), not where a guard rail is.
            for at in np.arange(POST_EVERY * (0.25 if side > 0 else 0.75), s[-1], POST_EVERY):
                i = int(np.searchsorted(s, at))
                if i >= len(r.pts) or not ok[i]:
                    continue
                p = r.pts[i] + out[i] * (r.hw + 0.75)
                if on_paved(p[0:1], p[1:2])[0] or _covered(roads, index, ri, p[None, :], margin=1.5)[0]:
                    continue
                g = ground(p[0], p[1])
                if g is None or g > edge_z[i] + 0.6 or g < edge_z[i] - 1.2:
                    continue
                junction = _covered(roads, index, ri, p[None, :], margin=JUNCTION_NEAR)[0]
                _delineator(mesh, p, d[i], out[i], g - 0.2, g + 1.0, right=side < 0, junction=junction)
                posts += 1
    joined = _join_ends(mesh, roads, index, ends)
    log(f"Roadside: {joined} footway corners joined, {len(ends) - 2 * joined} footway ends ramped down")
    islands, giveway = _roundabouts(mesh, roads, index)
    log(f"Roadside: {islands} roundabout islands, {giveway} give-way lines")
    log(f"Roadside: {verge_m / 500:.1f} km of verges, {posts} posts, "
        f"{walk_m / 1000:.1f} km of sidewalks")
    return mesh


def _osm_rails(roads, index, ways, ground, reach=4.0):
    """Guard rails along the OSM lines. Within `reach` of a carriageway edge a rail is moved to
    RAIL_OFF beyond that edge (OSM lines lie a metre or two off) at the road edge height; further
    away it stands on the ground. Never on a carriageway. Returns the lines (guardrails.lines)."""
    built = []
    for w in ways:
        p = R.resample(np.asarray(w.pts, float), R.STEP)
        if len(p) < 3:
            continue
        n = len(p)
        base, zb, out = np.zeros((n, 2)), np.full(n, np.nan), np.zeros((n, 2))
        for k in range(n):
            best = None
            lo = p[k] - (reach + 12)
            hi = p[k] + (reach + 12)
            for ri, si in index.near(lo[0], lo[1], hi[0], hi[1]):
                r = roads[ri]
                if r.z is None or r.tunnel or (r.keep is not None and not (r.keep[si] or r.keep[si + 1])):
                    continue
                t, dist, off = R._project(p[k][None], r.pts[si], r.pts[si + 1])
                gap = dist[0] - r.hw
                if gap < reach and (best is None or gap < best[0]):
                    best = (gap, ri, si, float(t[0]), float(off[0]))
            if best is None:
                g = ground(*p[k])
                base[k], zb[k] = p[k], (np.nan if g is None else float(g) - 0.0)
                continue
            gap, ri, si, t, off = best
            r = roads[ri]
            dv = r.pts[si + 1] - r.pts[si]
            dv /= max(np.linalg.norm(dv), 1e-9)
            left = np.array([-dv[1], dv[0]])
            sgn = 1.0 if off >= 0 else -1.0
            c = r.pts[si] + (r.pts[si + 1] - r.pts[si]) * t
            hwp = r.hw + (0.0 if r.flare is None else r.flare[si] * (1 - t) + r.flare[si + 1] * t)
            base[k] = c + left * sgn * (hwp + RAIL_OFF)
            out[k] = left * sgn
            zb[k] = float(r.surface_z(si, t, sgn * r.hw))
        if np.isnan(zb).any():
            ok = ~np.isnan(zb)
            if ok.sum() < 3:
                continue
            zb = np.interp(np.arange(n), np.flatnonzero(ok), zb[ok])
        # direction / facing for points away from roads: perpendicular to the line
        d = np.gradient(base, axis=0)
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        none = np.linalg.norm(out, axis=1) < 0.5
        out[none] = np.column_stack([d[none, 1], -d[none, 0]])
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(base, axis=0), axis=1))]
        keep = ~_covered(roads, index, -1, base, margin=0.2)
        for run in R._runs(keep):
            if run.stop - run.start >= 3:
                built.append((base[run], zb[run], out[run]))
    return built


def _sidewalk(mesh, roads, index, ri, r, out, d, s, edge_z, allowed, ground, grid, cell, ends, trams=None) -> int:
    """Kerb + footway on one side of road r (out = unit vectors to that side). Returns metres built.
    The open ends are added to `ends` (see _join_ends)."""
    n = len(r.pts)
    # Built-up on this side: a house within 12 m of a point 4 m beyond the edge (gaps < 20 m bridged).
    built = np.isfinite(_nearest_building(r.pts + out * (r.hw + 4.0), grid, cell, 12.0))
    built = np.convolve(built.astype(float), np.ones(21))[10:10 + n] > 0
    # Width: what is left before the nearest wall, at most WALK, changing only gently.
    wall = _nearest_building(r.pts + out * (r.hw + 0.5), grid, cell, WALK + 1.0)
    width = np.clip(np.where(np.isfinite(wall), wall + 0.25, WALK), 0.0, WALK)
    width = _min_filter(width, 6)
    width = np.convolve(np.pad(width, 10, mode="edge"), np.ones(21) / 21, mode="valid")
    # Along the rounded corner of a junction the kerb follows the widened edge round into the side
    # street, so the footways of both streets meet at the corner.
    edge = r.hw + (r.flare if r.flare is not None else 0.0)
    edge = np.broadcast_to(edge, (n,))[:, None]
    inner = r.pts + out * edge
    top = r.pts + out * (edge + KERB_W)
    outer = r.pts + out * (edge + width[:, None])
    g_out = _heights(ground, outer)
    # Streets cut the footway; driveways and tracks cross it over a lowered kerb.
    street = _covered(roads, index, ri, outer, margin=0.2, min_prio=3) | \
        _covered(roads, index, ri, top, margin=0.2, min_prio=3)
    if trams is not None:
        street |= trams.across(inner, outer, False)
    drive = _covered(roads, index, ri, outer, margin=0.6) | _covered(roads, index, ri, top, margin=0.6)
    drive = (np.convolve(drive.astype(float), np.ones(5))[2:2 + n] > 0) & ~street
    kerb = np.where(drive, KERB_LOW, KERB)
    kerb = np.convolve(np.pad(kerb, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    z_in = edge_z + kerb
    z_out = z_in + 0.02 * width                                    # a flat footway with 2 % fall
    g = np.nan_to_num(g_out, nan=-1e9)
    ok = allowed & built & (width >= WALK_MIN) & ~np.isnan(g_out) & ~street
    ok &= (g < z_out + 0.10) & (g > z_out - 1.0)                 # not buried, not on a high wall
    # Short interruptions (a narrow spot, a hump in the ground) are bridged if nothing real is there.
    gaps = ~ok
    for run in R._runs(gaps):
        if 0 < run.start and run.stop < n and run.stop - run.start <= 8 and not street[run].any() \
                and allowed[run].all() and not np.isnan(g_out[run]).any():
            ok[run] = True
            width[run] = np.maximum(width[run], WALK_MIN)
            outer[run] = r.pts[run] + out[run] * (edge[run] + width[run, None])
            z_out[run] = z_in[run] + 0.02 * width[run]
    built_m = 0
    for run in R._runs(ok):
        if run.stop - run.start < 10:
            continue
        for i in range(run.start, run.stop - 1):
            j = i + 1
            v0, v1 = s[i] / 2, s[j] / 2
            foot_i, foot_j = inner[i] - out[i] * KERB_RAMP, inner[j] - out[j] * KERB_RAMP
            kerb_face = [(*foot_i, edge_z[i] - 0.01), (*foot_j, edge_z[j] - 0.01),
                         (*inner[j], z_in[j]), (*inner[i], z_in[i])]
            _face(mesh, "sw_curb", kerb_face, np.r_[-out[i], 0.0], [(v0, 0), (v1, 0), (v1, 0.3), (v0, 0.3)])
            kerb_top = [(*inner[i], z_in[i]), (*inner[j], z_in[j]), (*top[j], z_in[j]), (*top[i], z_in[i])]
            _face(mesh, "sw_curb", kerb_top, (0, 0, 1), [(v0, 0.3), (v1, 0.3), (v1, 0.6), (v0, 0.6)])
            walk = [(*top[i], z_in[i] + 0.003), (*top[j], z_in[j] + 0.003), (*outer[j], z_out[j]), (*outer[i], z_out[i])]
            _face(mesh, "sw_walk", walk, (0, 0, 1), [(0, v0), (0, v1), (width[j] / 2, v1), (width[i] / 2, v0)])
            # Back face down to the terrain where the footway stands above it (embankments).
            if z_out[i] - g_out[i] > 0.08 or z_out[j] - g_out[j] > 0.08:
                back = [(*outer[i], z_out[i]), (*outer[j], z_out[j]),
                        (*outer[j], min(g_out[j], z_out[j]) - 0.1), (*outer[i], min(g_out[i], z_out[i]) - 0.1)]
                _face(mesh, "sw_curb", back, np.r_[out[i], 0.0], [(v0, 0.6), (v1, 0.6), (v1, 1), (v0, 1)])
            built_m += 1
        for i, sgn in ((run.start, -1.0), (run.stop - 1, 1.0)):
            ends.append(dict(ri=ri, d=sgn * d[i], out=out[i], inner=inner[i], top=top[i], outer=outer[i],
                             ze=edge_z[i], zi=z_in[i], zo=z_out[i], g=g_out[i]))
    return built_m


JOIN = 3.5     # m: footway ends this close (the corner of two streets) are joined


def _join_ends(mesh, roads, index, ends) -> int:
    """The footways of two streets meeting at a corner stopped 1-3 m before each other, each with its own
    ramp down: a jagged kerb with a hole in it (Basel). Such ends are joined by a strip; every other end
    is closed by a ramp. Returns the number of corners joined."""
    pairs = []
    P = np.array([e["inner"] for e in ends]).reshape(-1, 2)
    for i, a in enumerate(ends):
        for j in np.flatnonzero(np.linalg.norm(P[i + 1:] - a["inner"], axis=1) < JOIN) + i + 1:
            c = ends[j]
            if c["ri"] == a["ri"] or abs(a["zi"] - c["zi"]) > 0.2:
                continue
            gi, go = c["inner"] - a["inner"], c["outer"] - a["outer"]
            if np.linalg.norm(go) > JOIN or a["out"] @ c["out"] < -0.3:
                continue
            # each lies ahead of the other (the outer edges may just touch on the inside of the corner)
            if min(a["d"] @ gi, -(c["d"] @ gi)) < 0.0 or min(a["d"] @ go, -(c["d"] @ go)) < -0.6:
                continue
            mid = 0.5 * np.array([a["inner"] + c["inner"], a["top"] + c["top"], a["outer"] + c["outer"]])
            if any(_covered(roads, index, e["ri"], mid, margin=-0.3, min_prio=2).any() for e in (a, c)):
                continue                                         # a carriageway runs through between them
            pairs.append((float(np.linalg.norm(gi)), i, int(j)))
    used = set()
    n = 0
    for _, i, j in sorted(pairs):
        if i in used or j in used:
            continue
        used |= {i, j}
        n += 1
        a, c = ends[i], ends[j]
        fa, fc = a["inner"] - a["out"] * KERB_RAMP, c["inner"] - c["out"] * KERB_RAMP
        L = float(np.linalg.norm(c["inner"] - a["inner"])) / 2
        out = a["out"] + c["out"]
        out = out / max(float(np.linalg.norm(out)), 1e-9)
        _face(mesh, "sw_curb", [(*fa, a["ze"] - 0.01), (*fc, c["ze"] - 0.01), (*c["inner"], c["zi"]),
                                (*a["inner"], a["zi"])], np.r_[-out, 0.0], [(0, 0), (L, 0), (L, 0.3), (0, 0.3)])
        _face(mesh, "sw_curb", [(*a["inner"], a["zi"]), (*c["inner"], c["zi"]), (*c["top"], c["zi"]),
                                (*a["top"], a["zi"])], (0, 0, 1), [(0, 0.3), (L, 0.3), (L, 0.6), (0, 0.6)])
        wa, wc = (float(np.linalg.norm(e["outer"] - e["top"])) / 2 for e in (a, c))
        _face(mesh, "sw_walk", [(*a["top"], a["zi"] + 0.003), (*c["top"], c["zi"] + 0.003), (*c["outer"], c["zo"]),
                                (*a["outer"], a["zo"])], (0, 0, 1), [(0, 0), (0, L), (wc, L), (wa, 0)])
        if max(a["zo"] - a["g"], c["zo"] - c["g"]) > 0.08 and np.linalg.norm(c["outer"] - a["outer"]) > 0.05:
            _face(mesh, "sw_curb", [(*a["outer"], a["zo"]), (*c["outer"], c["zo"]),
                                    (*c["outer"], min(c["g"], c["zo"]) - 0.1), (*a["outer"], min(a["g"], a["zo"]) - 0.1)],
                  np.r_[out, 0.0], [(0, 0.6), (L, 0.6), (L, 1), (0, 1)])
    for i, e in enumerate(ends):
        if i in used:
            continue
        ramp = e["d"] * 0.5                                      # ends ramp down as well
        _face(mesh, "sw_curb", [(*(e["inner"] + ramp), e["ze"] - 0.01), (*(e["outer"] + ramp), min(e["g"], e["zo"]) - 0.01),
                                (*e["outer"], e["zo"]), (*e["inner"], e["zi"])], np.r_[e["d"], 0.0],
              [(0, 0), (0.6, 0), (0.6, 0.3), (0, 0.3)])
        # the sides of the ramp: towards the road (from the slanted kerb's foot) and away from it
        foot = (*(e["inner"] - e["out"] * KERB_RAMP), e["ze"] - 0.01)
        tip, back = (*(e["inner"] + ramp), e["ze"] - 0.01), (*(e["outer"] + ramp), min(e["g"], e["zo"]) - 0.01)
        for tri, want in (((foot, tip, (*e["inner"], e["zi"])), -e["out"]),
                          ((back, (*e["outer"], min(e["g"], e["zo"]) - 0.01), (*e["outer"], e["zo"])), e["out"])):
            a, b, c = (np.asarray(v, float) for v in tri)
            nv = np.cross(b - a, c - a)
            if np.linalg.norm(nv) < 1e-6:
                continue
            if nv @ np.r_[want, 0.0] < 0:
                b, c, nv = c, b, -nv
            mesh.add_tri("sw_curb", [tuple(a), tuple(b), tuple(c)], tuple(nv / np.linalg.norm(nv)),
                         [(0, 0), (0.3, 0), (0.3, 0.3)])
    return n


def _deck_walks(mesh, roads, index, ri, r, grid, cell, decks=None, trams=None) -> int:
    """Footways on a bridge deck in a village, where the street has sidewalks: kerb and footway on
    the deck, the parapet stands beyond them (r.walks, see roads.bridge_structures)."""
    n = len(r.pts)
    d = r.dirs()
    left = np.column_stack([-d[:, 1], d[:, 0]])
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(r.pts, axis=0), axis=1))])
    built_m = 0
    # (the edge moves out where the deck widens, at merging ramps: a footway at the plain half width lay
    # across the lane there and left a hole between the road and the parapet, Hardbruecke)
    fl = r.flare if r.flare is not None and len(r.flare) == n else np.zeros(n)
    hw = (r.hw + fl)[:, None]
    for side in (-1.0, 1.0):
        out = side * left
        if not _wants_walk(r, side) or r.priority < 2:
            continue
        if not np.isfinite(_nearest_building(r.pts + out * (r.hw + 4.0), grid, cell, 30.0)).any():
            continue
        edge_z = R.section(roads, index, ri, np.arange(n), np.array([side]))[1][:, 0]
        on_other = _covered(roads, index, ri, r.pts + out * (hw + WALK), margin=0.2, min_prio=3)
        if on_other.all():
            continue
        # (another deck joining at this level: kerb and footway lay across its lanes and the tram rails)
        other = np.zeros(n, bool)
        if decks:
            # (up to 7 m beyond: between two carriageways of one bridge there is no footway, it stood as a raised
            # strip in the middle of the Hardbruecke)
            for w_ in (0.0, 0.5 * WALK, WALK, 3.0, 5.0, 7.0):
                other |= bridges._level_blocked(decks, roads, ri, r.pts + out * (hw + w_), edge_z)
        if trams is not None:
            other |= trams.across(r.pts + out * hw, r.pts + out * (hw + WALK), True)
        for run in R._runs(~other):           # no loose bits
            if s[run.stop - 1] - s[run.start] < 10.0 and (run.start > 0 or run.stop < n):
                other[run] = True
        if other.all():
            continue
        r.walks[side] = WALK
        inner, top, outer = (r.pts + out * hw, r.pts + out * (hw + KERB_W), r.pts + out * (hw + WALK))
        z_in = edge_z + KERB
        z_out = z_in + 0.02 * WALK
        for i in range(n - 1):
            j = i + 1
            if other[i] or other[j]:
                continue
            v0, v1 = s[i] / 2, s[j] / 2
            _face(mesh, "sw_curb", [(*(inner[i] - out[i] * KERB_RAMP), edge_z[i] - 0.01),
                                    (*(inner[j] - out[j] * KERB_RAMP), edge_z[j] - 0.01),
                                    (*inner[j], z_in[j]), (*inner[i], z_in[i])],
                  np.r_[-out[i], 0.0], [(v0, 0), (v1, 0), (v1, 0.3), (v0, 0.3)])
            _face(mesh, "sw_curb", [(*inner[i], z_in[i]), (*inner[j], z_in[j]), (*top[j], z_in[j]), (*top[i], z_in[i])],
                  (0, 0, 1), [(v0, 0.3), (v1, 0.3), (v1, 0.6), (v0, 0.6)])
            _face(mesh, "sw_walk", [(*top[i], z_in[i] + 0.003), (*top[j], z_in[j] + 0.003),
                                    (*outer[j], z_out[j]), (*outer[i], z_out[i])],
                  (0, 0, 1), [(0, v0), (0, v1), (WALK / 2, v1), (WALK / 2, v0)])
            built_m += 1
    return built_m


def _roundabouts(mesh, roads, index):
    """Every roundabout: a flat concrete island flush with the ring (no kerb, no line: a disc that
    lies in one plane with the ring's heights, its rim tucked 1 cm under the ring's inner edge), and
    a Swiss give-way line (white dashes 0.5 m / 0.5 m) across the incoming half of every entry."""
    islands = lines = 0
    rings = [ri for ri, r in enumerate(roads) if r.ring and r.z is not None]
    for c, rin, (a, b, cc) in R.islands(roads):
        rout = rin + 2 * min(roads[ri].hw for ri in rings)
        n, k_rings = 72, 10
        ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
        unit = np.column_stack([np.cos(ang), np.sin(ang)])
        mine = [ri for ri in rings if np.min(np.linalg.norm(roads[ri].pts - c, axis=1)) < rout + 2.0]
        # Radius per direction: rings are rarely true circles, a disc of the mean radius reached
        # up to 2.4 m into the carriageway where the ring is narrower.
        rp = np.concatenate([roads[ri].pts for ri in mine]) - c
        hw_in = min(roads[ri].hw for ri in mine)
        pa = np.arctan2(rp[:, 1], rp[:, 0])
        gap_ang = np.abs((ang[:, None] - pa[None, :] + np.pi) % (2 * np.pi) - np.pi)
        r_cl = np.linalg.norm(rp, axis=1)[np.argmin(gap_ang, axis=1)]
        r_rim = np.clip(r_cl - hw_in + 0.4, 1.0, None)[:, None]     # under the ring's inner edge
        rim = c + r_rim * unit

        def ring_z(q):
            """The ring's own surface at points q (nearest ring segment), NaN off the ring."""
            zq = np.full(len(q), np.nan)
            best = np.full(len(q), np.inf)
            for ri in mine:
                r = roads[ri]
                for si in range(len(r.pts) - 1):
                    t, dist, off = R._project(q, r.pts[si], r.pts[si + 1])
                    better = (dist < best) & (dist < r.hw + 0.5)
                    if better.any():
                        best[better] = dist[better]
                        zq[better] = r.surface_z(si, t[better], off[better])
            return zq
        plane = a + b * rim[:, 0] + cc * rim[:, 1]
        z_rim = ring_z(rim)
        z_rim = np.where(np.isnan(z_rim), plane, z_rim) - 0.01
        part = mesh.part("rs_island")
        base = len(part.positions)
        verts = [(float(c[0]), float(c[1]), float(a + b * c[0] + cc * c[1]))]
        for k in range(1, k_rings + 1):
            f = k / k_rings
            q = c + f * r_rim * unit
            # flat plane inside, eased onto the measured ring edge over the outer metre
            w = np.clip((f * r_rim[:, 0] - (r_rim[:, 0] - 1.0)) / 1.0, 0.0, 1.0)
            z = a + b * q[:, 0] + cc * q[:, 1] + w * w * (3 - 2 * w) * (z_rim - plane)
            zr = ring_z(q)                       # never on top of the ring
            z = np.where(np.isnan(zr), z, np.minimum(z, zr - 0.01))
            verts += [(float(x), float(y), float(zz)) for (x, y), zz in zip(q, z)]
        for (x, y, z) in verts:
            part.positions.append((x, y, z))
            part.normals.append((0.0, 0.0, 1.0))
            part.uvs.append((x / 4.0, y / 4.0))
        for j in range(n):                      # centre fan
            part.indices.append((base, base + 1 + j, base + 1 + (j + 1) % n))
        for k in range(1, k_rings):
            o0, o1 = base + 1 + (k - 1) * n, base + 1 + k * n
            for j in range(n):
                j2 = (j + 1) % n
                part.indices.append((o0 + j, o1 + j, o1 + j2))
                part.indices.append((o0 + j, o1 + j2, o0 + j2))
        islands += 1
        # give-way lines on the roads that run into this roundabout
        for ri, r in enumerate(roads):
            if r.ring or r.z is None or r.bridge or len(r.pts) < 4:
                continue
            for end in (0, 1):
                p_end = r.pts[0] if end == 0 else r.pts[-1]
                if np.linalg.norm(p_end - c) > rout + 1.0:
                    continue
                d_c = np.linalg.norm(r.pts - c, axis=1)
                order = np.arange(len(r.pts)) if end == 1 else np.arange(len(r.pts))[::-1]
                outside = [i for i in order if d_c[i] >= rout + 0.4]
                if not outside:
                    continue
                i = outside[-1]                      # the last point before the ring edge
                dvec = r.dirs()[i] * (1.0 if end == 1 else -1.0)      # direction towards the ring
                left = np.array([-dvec[1], dvec[0]])
                base = r.pts[i] - left * (r.hw - 0.3)          # from the right-hand edge line ...
                span = (2 * r.hw - 0.6) if r.oneway else (r.hw - 0.3)   # ... to the centre (one way: across)
                hwp = r.hw + (r.flare[i] if r.flare is not None else 0.0)
                sgn = 1.0 if end == 1 else -1.0           # section offsets are left of the way's direction
                for s0 in np.arange(0.0, span - 0.2, 1.0):
                    s1 = min(s0 + 0.5, span)
                    a, b = base + left * s0, base + left * s1
                    # paint follows the surface across (camber, tilt): a flat dash floated on it
                    o = sgn * (np.array([s0, s1]) - (r.hw - 0.3)) / hwp
                    za, zb = R.section(roads, index, ri, np.array([i]), o)[1][0] + 0.012
                    q = [(*a, za), (*b, zb), (*(b - dvec * 0.3), zb), (*(a - dvec * 0.3), za)]
                    _face(mesh, "rs_paint", q, (0, 0, 1), [(0, 0), (1, 0), (1, 1), (0, 1)])
                lines += 1
    return islands, lines


POST_W, POST_D = 0.12, 0.10    # delineator: width along the road, depth across it
POST_SLANT = 0.05               # the top falls this much towards the road
BAND = (0.05, 0.27)             # black band: metres below the (slanted) top
JUNCTION_NEAR = 12.0            # another road this close: orange reflector (exit or side road)


def _delineator(mesh, p, t, n, z0, z1, right, junction=False):
    """Delineator post as in Germany/Switzerland: white, the top cut at a slant towards the road and
    a black band parallel to it. Traffic with the post on its right sees one long rectangular
    reflector (orange at exits and side roads), traffic with it on its left two round ones.
    Texture atlas quarters (u): white rectangle | two dots | plain band | orange rectangle. The
    reflectors are also small emissive quads, so they shine in the dark and in headlights."""
    h = z1 - z0
    w, dd = POST_W / 2, POST_D / 2
    c = [p - t * w - n * dd, p + t * w - n * dd, p + t * w + n * dd, p - t * w + n * dd]
    top = [z1 - POST_SLANT, z1 - POST_SLANT, z1, z1]          # corners on the road side are lower
    rect = 3 if junction else 0
    # (corner a, corner b, atlas quarter); the -t face is seen by traffic driving along t
    faces = [(0, 1, 2), (1, 2, 1 if right else rect), (2, 3, 2), (3, 0, rect if right else 1)]
    for ia, ib, k in faces:
        a, b = c[ia], c[ib]
        mid = (a + b) / 2 - p
        u0, u1 = k / 4 + 0.01, (k + 1) / 4 - 0.01
        _face(mesh, "rs_post", [(*a, z0), (*b, z0), (*b, top[ib]), (*a, top[ia])], (mid[0], mid[1], 0.0),
              [(u0, (top[ia] - z0) / h), (u1, (top[ib] - z0) / h), (u1, 0.0), (u0, 0.0)])
        if k == 2:
            continue
        out = mid / max(np.linalg.norm(mid), 1e-9) * 0.004
        m = (a + b) / 2 + out
        e = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        zt = (top[ia] + top[ib]) / 2
        mat = "rs_reflector_amber" if k == 3 else "rs_reflector"
        spots = [(0.09, 0.23, 0.018)] if k in (0, 3) else [(0.10, 0.145, 0.02), (0.175, 0.22, 0.02)]
        for lo, hi, half in spots:
            q = [(*(m - e * half), zt - hi), (*(m + e * half), zt - hi), (*(m + e * half), zt - lo), (*(m - e * half), zt - lo)]
            _face(mesh, mat, q, (mid[0], mid[1], 0.0), [(0, 0), (1, 0), (1, 1), (0, 1)])
    _face(mesh, "rs_post", [(*q, z) for q, z in zip(c, top)], np.r_[-n * POST_SLANT, POST_D],
          [(0.505, 0.0), (0.51, 0.0), (0.51, 0.005), (0.505, 0.005)])


def _post(mesh, mat, p, t, n, z0, z1, w, uv_h=False):
    """Square post; UV v runs 0..1 over its height (for the delineator's band)."""
    h = z1 - z0
    corners = [p - t * w / 2 - n * w / 2, p + t * w / 2 - n * w / 2, p + t * w / 2 + n * w / 2, p - t * w / 2 + n * w / 2]
    for a, b in zip(corners, corners[1:] + corners[:1]):
        mid = (a + b) / 2 - p
        _face(mesh, mat, [(*a, z0), (*b, z0), (*b, z1), (*a, z1)], (mid[0], mid[1], 0.0),
              [(0, 0), (1, 0), (1, 1 if uv_h else h), (0, 1 if uv_h else h)])
    top = [(*c, z1) for c in corners]
    _face(mesh, mat, top, (0, 0, 1), [(0, 0.99), (1, 0.99), (1, 1), (0, 1)])
