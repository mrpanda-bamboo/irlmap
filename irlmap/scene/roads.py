"""Road network: classification, smoothing, height profiles, junctions and road surface meshes.

Every drivable road becomes its own surface mesh in AC. The terrain below is
pulled slightly under it (see terrain.py), so the car always drives on the
smooth road mesh, never on the coarser ground.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .. import native
from ..mesh import Mesh

# highway -> (default width m, default lanes, priority, surface)
ROAD_CLASSES = {
    "motorway": (11.0, 2, 10, "asphalt"),
    "trunk": (9.0, 2, 9, "asphalt"),
    "primary": (7.5, 2, 8, "asphalt"),
    "secondary": (7.0, 2, 7, "asphalt"),
    "tertiary": (6.0, 2, 6, "asphalt"),
    "motorway_link": (5.5, 1, 7, "asphalt"),
    "trunk_link": (5.5, 1, 7, "asphalt"),
    "primary_link": (5.5, 1, 6, "asphalt"),
    "secondary_link": (5.5, 1, 5, "asphalt"),
    "tertiary_link": (5.0, 1, 5, "asphalt"),
    "unclassified": (5.0, 2, 4, "asphalt"),
    "residential": (5.0, 2, 4, "asphalt"),
    "living_street": (4.5, 1, 3, "asphalt"),
    "road": (5.0, 2, 3, "asphalt"),
    "service": (3.5, 1, 2, "asphalt"),
    "track": (3.0, 1, 1, "gravel"),
}
UNPAVED = {"unpaved", "gravel", "fine_gravel", "compacted", "dirt", "earth", "ground",
           "grass", "mud", "sand", "pebblestone", "rock", "woodchips", "grass_paver"}
MARKED = {"motorway", "trunk", "primary", "secondary", "tertiary", "motorway_link", "trunk_link",
          "primary_link", "secondary_link", "tertiary_link"}

STEP = 1.0          # metres between centreline samples
SINK = 0.04         # terrain sits this far below the road surface
CAMBER = 0.02       # 2 % cross fall to both sides on two-way roads
CYCLE_LANE = 1.5    # painted Velostreifen (as textures.CYCLE_W)
SKIRT = 0.35        # road edge skirt that dips into the terrain


@dataclass
class Road:
    id: int
    kind: str
    pts: np.ndarray            # (k, 2) smoothed centreline, STEP spacing
    width: float
    lanes: int
    oneway: bool
    bridge: bool
    surface: str               # "asphalt" | "gravel"
    priority: int
    marked: bool
    name: str = ""
    on_route: bool = False
    z: np.ndarray | None = None
    keep: np.ndarray | None = None   # points that get a road mesh (False inside a junction owner)
    pinned: np.ndarray | None = None  # points whose height is taken from a more important road
    pin_at: list | None = None        # per pinned point: (owner road, segment, t, offset) it follows
    ring: bool = False                # roundabout: owns its junctions, approaches give way
    linked: tuple = ()                # roads continuing this one end to end (one height profile)
    tunnel: bool = False              # (bridge is also set: both float free of the terrain)
    flare: np.ndarray | None = None   # extra half width per point: rounded corners at junctions
    sidewalk: str = ""                # OSM: both | left | right | no ('' = not tagged)
    tan: np.ndarray | None = None     # unit tangents; mitred at chain joints (see dirs)
    paved: np.ndarray | None = None   # points on a paved area: no own ribbon, the area is the surface
    tilt: np.ndarray | None = None    # cross slope (dz per m to the left) taken over from a road it joins
    crown: np.ndarray | None = None   # share of the camber kept (fades out towards such a junction)
    street: tuple | None = None       # (priority, width, length) of the whole street this piece is part of
    uv: tuple = (0.0, 1.0)            # texture v at point 0 and its direction: continuous along the street
    chain: list | None = None         # the street's pieces in driving order [(road, reversed?)] (shared list)
    maxspeed: str = ""                # OSM maxspeed (signs, AI speed)
    urban: np.ndarray | None = None   # per point: built-up area (houses close by, see mark_urban)
    cycle: str = ""                   # OSM painted cycle lane: both | left | right | '' (yellow Swiss Velostreifen)
    lane_widths: tuple = ()           # (forward lanes, backward lanes) from lanes:forward/backward
    mark: np.ndarray | None = None    # per point marking code (assign_markings), marked two-way roads
    zebras: list = field(default_factory=list)  # (m along the road, half length) of its painted crossings
    bank: np.ndarray | None = None    # superelevation per point (dz per m to the left, see superelevate)
    width_src: str = "default"        # where the width comes from: carriageway | av | tag | est | default
    island: np.ndarray | None = None  # per point extra half width around a traffic island (island_room)
    isles: list = field(default_factory=list)     # traffic islands in this way: [s_a, s_b, width, edges, centre]
    parking: dict = field(default_factory=dict)   # {"left"/"right": lane | parallel | ...} street parking
    cut: np.ndarray | None = None      # (n, 2) signed offset limits [right (<= 0), left (>= 0)] of the built ribbon
    #                                    where another road runs beside it at another level (level_cuts)
    beside: np.ndarray | None = None   # points held level with the carriageway beside them (level_sides)
    cut_other: np.ndarray | None = None   # (n, 2) that other road per side (-1: none) ...
    cut_low: np.ndarray | None = None     # (n, 2) ... and whether this road is the lower one (it carries the wall)
    nodes: np.ndarray | None = None    # OSM vertices of the way (shared with another way = a real junction)
    lane_hw: np.ndarray | None = None  # half width between the painted edges per point (ease_lanes): hw, but running
    #                                    smoothly into a narrower piece of the same street
    structure: str = ""                # bridges: "stone" (masonry / arch / built before STONE_BEFORE) or ""

    def dirs(self) -> np.ndarray:
        """Unit tangents per point. Where two pieces of one street meet, both ends share the mean
        direction (a mitre), so the ribbons close without a wedge on the outside of a bend."""
        if self.tan is None or len(self.tan) != len(self.pts):
            d = np.gradient(self.pts, axis=0)
            self.tan = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        return self.tan

    @property
    def rank(self) -> float:
        """Junction order. A street split into OSM pieces ranks as the whole street (its highest
        class and width, then its length), so a through road never gives way to a side street of the
        same class just because OSM ends a piece at the junction (that put a crest and the side
        street's surface into the middle of the through road)."""
        pri, width, length = (self.priority, self.width, 0.0) if self.street is None else self.street
        # (tested: the route bonus for the whole street a route piece belongs to only moved a dip at
        # Glarus km 0.03 from the through road onto the route; no gain on the step counts)
        return (pri + (20 if self.on_route else 0) + (30 if self.ring else 0)) * 100 + width + min(length, 9999.0) * 1e-5

    @property
    def hw(self) -> float:
        return self.width / 2

    def surface_z(self, i, t, offset):
        """Road surface height at segment i, fraction t, signed lateral offset (positive to the left;
        beyond the edges the edge height carries on)."""
        zc = self.z[i] + t * (self.z[i + 1] - self.z[i])
        o = np.clip(offset, -self.hw, self.hw)
        cam = 0.0 if self.oneway else CAMBER
        cr = 1.0 if self.crown is None else self.crown[i] + t * (self.crown[i + 1] - self.crown[i])
        cam = cam * cr
        bk = 0.0 if self.bank is None else (self.bank[i] + t * (self.bank[i + 1] - self.bank[i])) * cr
        cam = cam * (1.0 - np.clip(np.abs(bk) / CAMBER, 0.0, 1.0))
        tl = 0.0 if self.tilt is None else self.tilt[i] + t * (self.tilt[i + 1] - self.tilt[i])
        # the cross slope taken over from another road carries on over the rounded corners (it is
        # that road's gradient), the camber and the superelevation stop at the edge
        return zc - cam * np.abs(o) + bk * o + tl * np.clip(offset, -self.hw - 6.0, self.hw + 6.0)

    def cross_z(self, sel, off):
        """Surface heights at points sel (m,) and signed offsets off (m, k), before any laying."""
        o = np.clip(off, -self.hw, self.hw)
        cr = 1.0 if self.crown is None else self.crown[sel, None]
        cam = (0.0 if self.oneway else CAMBER) * cr
        bk = 0.0 if self.bank is None else self.bank[sel, None] * cr
        cam = cam * (1.0 - np.clip(np.abs(bk) / CAMBER, 0.0, 1.0))
        tl = 0.0 if self.tilt is None else self.tilt[sel, None]
        return self.z[sel, None] - cam * np.abs(o) + bk * o + tl * np.clip(off, -self.hw - 6.0, self.hw + 6.0)


VILLAGE_HOUSES = 6     # fewer houses along a stretch: a hamlet or some barns on a pass road, no built-up area
VILLAGE_SPACING = 40.0 # ... and at least one house per so many metres of road
URBAN_REACH = 14.0     # a building wall this close to the road edge: built-up area (as roadside.VILLAGE)
SPEED_NAMED = {"CH:urban": 50, "CH:rural": 80, "CH:motorway": 120, "CH:trunk": 100, "walk": 7,
               "CH:living_street": 20, "CH:zone30": 30, "CH:zone20": 20}


def parse_speed(v):
    """OSM maxspeed -> km/h (None if missing or unreadable). Knows the Swiss zone values."""
    if not v:
        return None
    v = str(v).strip()
    if v in SPEED_NAMED:
        return SPEED_NAMED[v]
    m = re.match(r"\s*(\d+)\s*(mph)?", v)
    if not m:
        return None
    return round(int(m.group(1)) * (1.609 if m.group(2) else 1))


def speed_limit(r) -> np.ndarray:
    """Legal speed (km/h) per point: the maxspeed tag, else the Swiss general limits (SVG Art. 4a):
    120 motorway, 100 Autostrasse (trunk), 50 in built-up areas, 80 elsewhere; living streets 20,
    service ways and tracks 30 (what people actually drive there)."""
    n = len(r.pts)
    tag = parse_speed(r.maxspeed)
    if tag:
        return np.full(n, float(tag))
    if r.kind in ("motorway", "motorway_link"):
        return np.full(n, 120.0 if r.kind == "motorway" else 80.0)
    if r.kind == "trunk":
        return np.full(n, 100.0)
    if r.kind == "living_street":
        return np.full(n, 20.0)
    if r.kind in ("service", "track"):
        return np.full(n, 30.0)
    urban = r.urban if r.urban is not None and len(r.urban) == n else np.zeros(n, bool)
    return np.where(urban, 50.0, 80.0)


def _village(line, houses, size):
    """Enough houses along this stretch of road for a built-up area?"""
    lo, hi = line.min(axis=0) - 60, line.max(axis=0) + 60
    near = np.flatnonzero(((houses > lo) & (houses < hi)).all(axis=1))
    n = sum(1 for k in near if np.min(np.linalg.norm(line - houses[k], axis=1)) < size[k] + URBAN_REACH + 6.0)
    length = float(np.sum(np.linalg.norm(np.diff(line, axis=0), axis=1)))
    return n >= max(VILLAGE_HOUSES, length / VILLAGE_SPACING)


def mark_urban(roads, building_rings, min_run=120.0, gap=150.0):
    """Road.urban per point: houses within URBAN_REACH of the edge, as stretches (gaps up to `gap` m
    between houses stay built-up, lone houses shorter than `min_run` m do not count, nor stretches with
    only a few houses, `_village`). Whole streets
    are handled in driving order, so a village does not end where an OSM piece ends."""
    from .roadside import _building_grid, _nearest_building
    grid, cell = _building_grid(building_rings)
    for r in roads:
        r.urban = np.isfinite(_nearest_building(r.pts, grid, cell, URBAN_REACH + r.hw)) if len(r.pts) else None
    houses = np.array([np.mean(ring, axis=0) for ring in building_rings], float).reshape(-1, 2)
    size = np.array([np.max(np.linalg.norm(np.asarray(ring) - c, axis=1)) for ring, c in zip(building_rings, houses)])
    count = 0
    for chain in chains(roads):
        parts = [roads[ri].urban[::-1] if rev else roads[ri].urban for ri, rev in chain]
        u = np.concatenate(parts).copy()
        line = np.concatenate([roads[ri].pts[::-1] if rev else roads[ri].pts for ri, rev in chain])
        gap_n, run_n = int(gap / STEP), int(min_run / STEP)
        for run in _runs(~u):                       # close short gaps inside the village
            if run.start > 0 and run.stop < len(u) and run.stop - run.start <= gap_n:
                u[run] = True
        for run in _runs(u):                         # drop lone houses
            if run.stop - run.start < run_n or not _village(line[run], houses, size):
                u[run] = False
        k = 0
        for (ri, rev), p in zip(chain, parts):
            seg = u[k:k + len(p)]
            roads[ri].urban = seg[::-1].copy() if rev else seg.copy()
            k += len(p)
            count += int(roads[ri].urban.sum())
    return count * STEP / 1000.0


BANK_MAX = 0.07        # superelevation outside built-up areas (VSS SN 640 120: up to 7 %)
BANK_URBAN = 0.04      # in built-up areas
BANK_SHARE = 0.5       # share of the centripetal demand v^2/(g R) taken by the superelevation
BANK_MIN_KMH = 40      # slower roads (service ways, zones, living streets) keep their camber
BANK_NONE = ("track", "path", "service", "living_street", "footway", "cycleway", "pedestrian")


def superelevate(roads):
    """Road.bank: curves get a one-sided cross fall towards their inside instead of the 2 % camber,
    as built on Swiss roads: q = share * v^2 / (127 R) for the legal speed, kept to 0 below the
    camber (gentle bends keep the roof profile) and to 7 % (4 % in towns). Worked out along whole
    streets with a run-in of about half a second per km/h (the twist runs over the transition curve,
    not in a step at an OSM joint). Bridges, tunnels, roundabouts and the last metres before a
    street end (usually a junction) stay unbanked. Returns metres of banked road."""
    banked = 0
    for chain in chains(roads):
        rs = [roads[ri] for ri, _ in chain]
        if any(r.ring for r in rs) or all(r.kind in BANK_NONE for r in rs):
            continue
        parts = [np.arange(len(roads[ri].pts))[::-1] if rev else np.arange(len(roads[ri].pts))
                 for ri, rev in chain]
        P = np.concatenate([roads[ri].pts[o] if k == 0 else roads[ri].pts[o][1:]
                            for k, ((ri, _), o) in enumerate(zip(chain, parts))])
        if len(P) < 12:
            continue
        def cat(get):
            return np.concatenate([get(roads[ri])[o] if k == 0 else get(roads[ri])[o][1:]
                                   for k, ((ri, _), o) in enumerate(zip(chain, parts))])
        v = cat(speed_limit)
        off = cat(lambda r: np.full(len(r.pts), r.bridge or r.tunnel or r.kind in BANK_NONE))
        urb = cat(lambda r: r.urban if r.urban is not None and len(r.urban) == len(r.pts)
                  else np.zeros(len(r.pts), bool))
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        s = np.r_[0.0, np.cumsum(seg)]
        head = np.unwrap(np.arctan2(*np.gradient(P, axis=0).T[::-1]))
        L = 15.0                                   # curvature over +-15 m (a 30 m chord)
        lo = np.interp(s - L, s, head)
        hi = np.interp(s + L, s, head)
        span = np.clip(s + L, 0, s[-1]) - np.clip(s - L, 0, s[-1])
        k = (hi - lo) / np.maximum(span, 1.0)      # 1/R, positive turning left
        q = BANK_SHARE * (v / 3.6) ** 2 * np.abs(k) / 9.81
        q = np.minimum(q, np.where(urb, BANK_URBAN, BANK_MAX))
        q = np.where((q < CAMBER) | (v < BANK_MIN_KMH) | off, 0.0, q)
        b = -np.sign(k) * q                        # inside of a left bend is on the left: lower
        # run-in: smoothed along the street (sigma in samples), never onto bridges or street ends
        run = np.clip(0.5 * np.median(v), 20.0, 60.0) / STEP
        b = smooth_1d(b, run / 2.0)
        ends = np.minimum(s, s[-1] - s)
        fade = np.clip((ends - 8.0) / 20.0, 0.0, 1.0)
        free = 1.0 - np.clip(smooth_1d(off.astype(float), run / 3.0) * 3.0, 0.0, 1.0)
        b = np.where(off, 0.0, b * fade * np.minimum(free, 1.0))
        b = np.where(np.abs(b) < 0.004, 0.0, b)
        if not np.any(b):
            continue
        at = 0
        for k_, ((ri, rev), o) in enumerate(zip(chain, parts)):
            n = len(o)
            piece = b[at:at + n] if k_ == 0 else b[at - 1:at - 1 + n]
            at += n if k_ == 0 else n - 1
            r = roads[ri]
            r.bank = np.zeros(len(r.pts))
            r.bank[o] = piece * (-1.0 if rev else 1.0)   # (left of the piece's own direction)
            banked += int((np.abs(r.bank) >= CAMBER).sum())
    return banked * STEP


def _num(v):
    m = re.match(r"\s*([0-9]+(?:[.,][0-9]+)?)", str(v)) if v is not None else None
    return float(m.group(1).replace(",", ".")) if m else None


def resample(pts: np.ndarray, step: float) -> np.ndarray:
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    pts = pts[np.concatenate([[True], seg > 1e-6])]
    if len(pts) < 2:
        return pts
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    n = max(2, int(np.ceil(s[-1] / step)) + 1)
    t = np.linspace(0, s[-1], n)
    return np.column_stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])])


def spline(pts: np.ndarray, closed=False, step=0.5) -> np.ndarray:
    """Centripetal Catmull-Rom curve through the OSM nodes (no overshoot, no loops): bends drawn
    with few nodes become round instead of a polygon. Every node stays on the curve, so junction
    nodes shared with other roads do not move."""
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    p = pts[np.concatenate([[True], seg > 1e-6])]
    if len(p) < 3:
        return p
    if closed:
        ring = p[:-1] if np.allclose(p[0], p[-1]) else p
        ext = np.vstack([ring[-1:], ring, ring[:2]])
    else:
        ext = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = [ext[1:2]]
    for k in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[k - 1], ext[k], ext[k + 1], ext[k + 2]
        t1 = max(float(np.linalg.norm(p1 - p0)), 1e-6) ** 0.5
        t2 = t1 + max(float(np.linalg.norm(p2 - p1)), 1e-6) ** 0.5
        t3 = t2 + max(float(np.linalg.norm(p3 - p2)), 1e-6) ** 0.5
        n = max(1, int(np.ceil(np.linalg.norm(p2 - p1) / step)))
        t = np.linspace(t1, t2, n + 1)[1:, None]
        a1 = (t1 - t) / t1 * p0 + t / t1 * p1
        a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
        a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
        b1 = (t2 - t) / t2 * a1 + t / t2 * a2
        b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
        out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    return np.vstack(out)


def smooth_line(pts: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing of a polyline with pinned end points (removes OSM node kinks)."""
    if len(pts) < 5 or sigma <= 0:
        return pts
    r = max(1, min(int(sigma * 3), len(pts) - 1))  # reflection needs r points on each side
    x = np.arange(-r, r + 1)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    out = np.empty_like(pts)
    for c in range(2):
        # Odd reflection about the end points keeps them in place and the tangent intact.
        p = pts[:, c]
        pad = np.concatenate([2 * p[0] - p[r:0:-1], p, 2 * p[-1] - p[-2:-r - 2:-1]])
        out[:, c] = np.convolve(pad, k, mode="valid")
    return out


def smooth_closed(pts: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing of a closed ring (first point == last point), no pinned seam."""
    ring = pts[:-1]
    if len(ring) < 5:
        return pts
    r = max(1, min(int(sigma * 3), len(ring) // 2))
    x = np.arange(-r, r + 1)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    pad = np.concatenate([ring[-r:], ring, ring[:r]])
    out = np.column_stack([np.convolve(pad[:, c], k, mode="valid") for c in range(2)])
    return np.vstack([out, out[:1]])


def smooth_1d(z: np.ndarray, sigma: float) -> np.ndarray:
    if len(z) < 3 or sigma <= 0:
        return z
    r = max(1, int(sigma * 3))
    x = np.arange(-r, r + 1)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    return np.convolve(np.pad(z, r, mode="edge"), k, mode="valid")


def _merge_open_rings(osm_ways, route_way_ids):
    """A roundabout mapped as several open ways (one had four pieces) is joined into
    one closed way, so it is a ring like any other (island, plane, give-way lines). Returns the new
    way list and the route way ids (the joined way is on the route if a piece was)."""
    from dataclasses import replace
    pieces = [w for w in osm_ways if w.tags.get("junction") in ("roundabout", "circular") and len(w.pts) >= 2
              and not np.allclose(w.pts[0], w.pts[-1]) and w.tags.get("highway") in ROAD_CLASSES]
    if not pieces:
        return osm_ways, route_way_ids
    used, merged, route = set(), [], set(route_way_ids)
    for start in pieces:
        if start.id in used:
            continue
        chain, pts = [start], start.pts
        while not np.allclose(pts[0], pts[-1], atol=0.05) and len(chain) <= len(pieces):
            nxt = next((w for w in pieces if w.id not in {c.id for c in chain} and w.id not in used
                        and np.allclose(w.pts[0], pts[-1], atol=0.05)), None)
            if nxt is None:
                break
            chain.append(nxt)
            pts = np.vstack([pts, nxt.pts[1:]])
        if len(chain) > 1 and np.allclose(pts[0], pts[-1], atol=0.05):
            used |= {c.id for c in chain}
            merged.append(replace(start, pts=pts))
            if any(c.id in route_way_ids for c in chain):
                route.add(start.id)
    if not merged:
        return osm_ways, route_way_ids
    return [w for w in osm_ways if w.id not in used] + merged, frozenset(route)


def _off_roofs(osm_ways, keep_ids=frozenset()):
    """Drop service ways on the roof or an upper floor of a building (parking decks, bus decks: layer or
    level >= 1 without being a bridge). The terrain knows only the ground, so they were drawn down there and
    the ramp leading up to them fell back off the roof. Ramps (bridges) that led only to them go too."""
    def num(t, key):
        try:
            return float(str(t.get(key, "0")).split(";")[0])
        except ValueError:
            return 0.0

    def service(w):
        return w.id not in keep_ids and w.tags.get("highway") == "service" and not w.tags.get("name")

    up = [w for w in osm_ways if service(w) and w.tags.get("bridge") in (None, "no") and
          (num(w.tags, "level") >= 1 or (num(w.tags, "layer") >= 1 and w.tags.get("service") == "parking_aisle"))]
    if not up:
        return osm_ways
    gone = {id(w) for w in up}
    ends = {tuple(np.round(p, 1)) for w in up for p in w.pts}
    while True:
        rest = [w for w in osm_ways if id(w) not in gone and w.tags.get("highway") in ROAD_CLASSES]
        used = defaultdict(int)
        for w in rest:
            for q in {tuple(np.round(p, 1)) for p in w.pts}:
                used[q] += 1
        more = [w for w in rest if service(w) and w.tags.get("bridge") not in (None, "no") and
                any(q in ends and used[q] == 1 for q in (tuple(np.round(w.pts[0], 1)), tuple(np.round(w.pts[-1], 1))))]
        if not more:
            break
        for w in more:
            gone.add(id(w))
            ends |= {tuple(np.round(p, 1)) for p in w.pts}
    return [w for w in osm_ways if id(w) not in gone]


LOOP_MIN = 30.0     # m round a loop from which a way that meets itself is cut there


def _split_loops(osm_ways):
    """A way that ends on a node of its own middle (a street that climbs round a bend and meets itself) becomes
    pieces that meet there like any other streets. As one road no junction rule saw the place: its own surface
    stood 0.7 m beside itself there. The loop is cut once more half way round, so every piece is an open line."""
    from dataclasses import replace
    out = []
    for w in osm_ways:
        p = np.asarray(w.pts, float)
        n = len(p)
        if n < 5 or w.tags.get("junction") in ("roundabout", "circular") or w.tags.get("area") == "yes" \
                or w.tags.get("highway") not in ROAD_CLASSES or np.allclose(p[0], p[-1], atol=0.01):
            out.append(w)
            continue
        cuts = set()
        for end, far in ((n - 1, 0), (0, n - 1)):
            d = np.hypot(*(p - p[end]).T)
            for k in np.flatnonzero(d < 0.01):
                if k in (0, n - 1) or abs(k - end) < 3:
                    continue
                a, b = sorted((int(k), end))
                run = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p[a:b + 1], axis=0).T))]
                if run[-1] < LOOP_MIN:
                    continue
                cuts |= {int(k), a + int(np.clip(np.abs(run - run[-1] / 2).argmin(), 1, b - a - 1))}
        ks = [0, *sorted(cuts), n - 1]
        out += [replace(w, pts=p[a:b + 1]) for a, b in zip(ks, ks[1:])] if cuts else [w]
    return out


def build(osm_ways, region, route_way_ids=frozenset()):
    """Drivable roads inside the region, smoothed and resampled to STEP."""
    roads = []
    osm_ways = _off_roofs(osm_ways, route_way_ids)
    osm_ways, route_way_ids = _merge_open_rings(osm_ways, route_way_ids)
    osm_ways = _split_loops(osm_ways)
    for w in osm_ways:
        t = w.tags
        hw = t.get("highway")
        if hw not in ROAD_CLASSES or t.get("area") == "yes":
            continue
        # (a covered bridge is a bridge: an old wooden bridge had no deck as a "tunnel")
        tunnel = t.get("tunnel") not in (None, "no") or (t.get("covered") == "yes" and t.get("bridge") in (None, "no"))
        if tunnel and w.id not in route_way_ids and (ROAD_CLASSES[hw][2] < 4 or t.get("tunnel") == "building_passage"):
            continue  # small tunnels (garages, passages under houses) off the route are left out
        if t.get("access") in ("no", "private") and w.id not in route_way_ids:
            continue
        dw, dl, prio, surf = ROAD_CLASSES[hw]
        lanes = int(_num(t.get("lanes")) or dl)
        oneway = t.get("oneway") in ("yes", "1", "-1", "true") or hw in ("motorway", "motorway_link") \
            or t.get("junction") in ("roundabout", "circular")
        # width:carriageway is the asphalt between the kerbs; width is often measured over the
        # sidewalks too (still better than nothing), est_width a mapper's guess
        width, src = None, "default"
        for key, name in (("width:carriageway", "carriageway"), ("width", "tag"), ("est_width", "est")):
            v = _num(t.get(key))
            if v is not None and 2.5 <= v <= 30.0:
                width, src = v, name
                break
        ring = t.get("junction") in ("roundabout", "circular") and len(w.pts) > 4             and np.allclose(w.pts[0], w.pts[-1])
        cyc = _cycle_tag(t, reverse=t.get("oneway") == "-1")
        if width is None:
            width = dw if "lanes" not in t else max(dw * 0.7, lanes * 3.2 + 0.6)
            # painted cycle lanes lie on the carriageway: it is wider by them
            width += CYCLE_LANE * (2 if cyc == "both" else 1 if cyc else 0)
            if ring:   # roundabout lanes scale with the ring: the centre island must stay an island
                radius = float(np.linalg.norm(w.pts[:-1] - w.pts[:-1].mean(axis=0), axis=1).mean())
                width = min(width, max(4.0, 0.62 * radius))
        if t.get("surface") in UNPAVED:
            surf = "gravel"
        elif hw == "track":
            surf = "asphalt" if t.get("surface") in ("asphalt", "concrete", "paved") else "gravel"
        sidewalk = _sidewalk_tag(t, reverse=t.get("oneway") == "-1")
        dense = resample(spline(w.pts if t.get("oneway") != "-1" else w.pts[::-1], closed=ring), STEP)
        if len(dense) < 2:
            continue
        dense = smooth_closed(dense, 2.5 / STEP) if ring else smooth_line(dense, sigma=2.5 / STEP)
        inside = region.contains(dense[:, 0], dense[:, 1])
        for run in _runs(inside):
            p = dense[run]
            if len(p) >= 3:
                roads.append(Road(w.id, hw, p, float(width), max(1, lanes), oneway,
                                  t.get("bridge") not in (None, "no") or tunnel, surf, prio,
                                  hw in MARKED and surf == "asphalt", t.get("name", ""),
                                  w.id in route_way_ids, ring=ring, tunnel=bool(tunnel), sidewalk=sidewalk,
                                  maxspeed=t.get("maxspeed", ""), cycle=cyc, width_src=src,
                                  parking=_parking_tag(t, reverse=t.get("oneway") == "-1"),
                                  structure=bridge_structure_tag(t), nodes=np.asarray(w.pts, float)))
    return roads


STONE_BEFORE = 1860     # a bridge built before this (OSM start_date) is an old masonry arch bridge
STONE_TAGS = {"stone", "masonry", "brick", "sandstone", "granite"}


def bridge_structure_tag(t) -> str:
    """"stone" for a masonry or arch bridge (OSM bridge:structure / material tags, or an old bridge:
    Basel's Mittlere Bruecke 1225, Bern's Nydeggbruecke 1840), else ""."""
    if t.get("bridge") in (None, "no"):
        return ""
    if t.get("bridge:structure") == "arch" or t.get("material") in STONE_TAGS \
            or t.get("bridge:material") in STONE_TAGS:
        return "stone"
    m = re.match(r"\s*~?(\d{3,4})", str(t.get("start_date", "")))
    return "stone" if m and int(m.group(1)) < STONE_BEFORE else ""


def _parking_tag(t, reverse=False) -> dict:
    """Street parking per side from parking:both|left|right (and the older parking:lane:*), only the
    kinds painted on the carriageway (lane, parallel): {"left": ..., "right": ...}."""
    out = {}
    for side in ("left", "right"):
        v = t.get(f"parking:{side}") or t.get("parking:both") or ""
        if v in ("lane", "street_side"):
            o = t.get(f"parking:{side}:orientation") or t.get("parking:both:orientation") or "parallel"
            if o == "parallel":
                out[side] = "lane"
        old = t.get(f"parking:lane:{side}") or t.get("parking:lane:both") or ""
        if old == "parallel" and (t.get(f"parking:lane:{side}:parallel") or t.get("parking:lane:both:parallel")
                                  or "on_street") == "on_street":
            out[side] = "parallel"
    if reverse:
        out = {("right" if k == "left" else "left"): v for k, v in out.items()}
    return out


def _cycle_tag(t, reverse=False) -> str:
    """Painted cycle lanes (cycleway=lane, cycleway:left/right/both=lane): both | left | right | ''.
    In Switzerland these are the yellow dashed Velostreifen on the carriageway."""
    lane = ("lane", "advisory", "exclusive")
    if t.get("cycleway") in lane or t.get("cycleway:both") in lane:
        return "both"
    l, r = t.get("cycleway:left") in lane, t.get("cycleway:right") in lane
    side = {(True, True): "both", (True, False): "left", (False, True): "right"}.get((l, r), "")
    if reverse and side in ("left", "right"):
        side = "right" if side == "left" else "left"
    return side


def _sidewalk_tag(t, reverse=False) -> str:
    """both | left | right | no from sidewalk=* and sidewalk:left/right/both=* ('' if untagged).
    'separate' counts as a sidewalk: there is one, it is just mapped as its own way."""
    yes = ("yes", "separate", "both")
    v = t.get("sidewalk") or t.get("sidewalk:both")
    if v in ("both", "yes", "separate"):
        side = "both"
    elif v in ("left", "right", "no", "none"):
        side = "no" if v == "none" else v
    else:
        l, r = t.get("sidewalk:left"), t.get("sidewalk:right")
        if l is None and r is None:
            return ""
        side = {(True, True): "both", (True, False): "left", (False, True): "right"}.get((l in yes, r in yes), "no")
    if reverse and side in ("left", "right"):
        side = "right" if side == "left" else "left"
    return side


# -- fitting roads and buildings together ----------------------------------------
def _edge_samples(rings, step=0.5):
    pts = []
    for ring in rings:
        closed = np.vstack([ring, ring[:1]])
        for a, b in zip(closed[:-1], closed[1:]):
            n = max(1, int(np.linalg.norm(b - a) / step))
            pts.append(a + (b - a) * (np.arange(n) / n)[:, None])
    return np.concatenate(pts) if pts else np.zeros((0, 2))


def unify_widths(roads):
    """One street, one width: OSM pieces of a street often differ (a width tag on one piece, the
    class default on the next), which put a step in the kerb line and changed the markings at the
    joint. Pieces of a chain with the same class, lanes and direction get the length-weighted
    median width. Returns the number of pieces changed."""
    changed = 0
    for chain in chains(roads):
        groups = defaultdict(list)
        for ri, _ in chain:
            r = roads[ri]
            if not r.ring:
                groups[(r.priority, r.lanes, r.oneway, r.surface)].append(r)
        for rs in groups.values():
            if len(rs) < 2:
                continue
            w = np.array([r.width for r in rs])
            ln = np.array([len(r.pts) for r in rs], float)
            order = np.argsort(w)
            cum = np.cumsum(ln[order])
            base = float(w[order][np.searchsorted(cum, cum[-1] / 2)])
            for r in rs:
                if abs(r.width - base) > 0.05:
                    r.width = base
                    changed += 1
    return changed


AV_RES = 0.25          # raster of the surveyed street areas (m)
AV_BLOCK = 64.0        # rasterised in blocks of this size, on demand
AV_REACH = 15.0        # half width searched across the road
AV_SHARE = 0.5         # at least this share of a street's probes must find both edges
AV_PCT = 40            # percentile of the probes (junction mouths and parking bays widen the area)


class _AreaMask:
    """Point-in-area lookups for polygons with holes, rasterised block by block with Pillow."""

    def __init__(self, polys):
        self.polys = polys
        self.box = np.array([[*o.min(axis=0), *o.max(axis=0)] for o, _ in polys]) if polys else np.zeros((0, 4))
        self.blocks = {}

    def _block(self, key):
        from PIL import Image, ImageDraw
        n = int(AV_BLOCK / AV_RES)
        x0, y0 = key[0] * AV_BLOCK, key[1] * AV_BLOCK
        out = np.zeros((n, n), bool)
        hit = np.flatnonzero((self.box[:, 0] < x0 + AV_BLOCK) & (self.box[:, 2] > x0)
                             & (self.box[:, 1] < y0 + AV_BLOCK) & (self.box[:, 3] > y0))
        for k in hit:
            outer, holes = self.polys[k]
            img = Image.new("1", (n, n), 0)
            d = ImageDraw.Draw(img)
            pix = lambda ring: [((x - x0) / AV_RES, (y - y0) / AV_RES) for x, y in ring]
            d.polygon(pix(outer), fill=1)
            for h in holes:
                d.polygon(pix(h), fill=0)
            out |= np.asarray(img, bool)
        return out

    def inside(self, pts):
        pts = np.asarray(pts, float).reshape(-1, 2)
        res = np.zeros(len(pts), bool)
        bk = np.floor(pts / AV_BLOCK).astype(int)
        for key in {tuple(b) for b in bk}:
            if key not in self.blocks:
                self.blocks[key] = self._block(key)
            m = self.blocks[key]
            sel = np.flatnonzero((bk[:, 0] == key[0]) & (bk[:, 1] == key[1]))
            ij = ((pts[sel] - np.array(key) * AV_BLOCK) / AV_RES).astype(int).clip(0, m.shape[0] - 1)
            res[sel] = m[ij[:, 1], ij[:, 0]]
        return res


def lane_cap(r) -> float:
    """Widest carriageway for the lanes a road has. The surveyed street area also takes in squares, tram
    tracks, parking bays and the other direction's lanes: Basel's Viaduktstrasse became one 12.8 m lane.
    What is left over beside the carriageway is paved as surveyed (scene/paved.py), so nothing goes missing."""
    n = max(r.lanes, 1) if r.oneway else max(r.lanes, 2)
    side = 1.5 if n == 1 else 0.8                       # (a bay or a cycle strip beside a single lane)
    cyc = CYCLE_LANE * {"both": 2, "left": 1, "right": 1}.get(getattr(r, "cycle", "") or "", 0)
    return n * (4.0 if r.priority >= 6 else 3.6) + max(side, cyc)


def av_widths(roads, street_polys, every=4):
    """Carriageway widths from the cadastral survey (AV land cover Strasse_Weg, which in the Swiss
    data model leaves out sidewalks and traffic islands): across the road every `every` m, from the
    centreline to both edges of the surveyed area. Per street (pieces of one class, lanes and
    direction, as unify_widths) a low percentile of the probes, if enough of them found both edges.
    A width:carriageway tag wins. Returns the number of pieces changed."""
    if not street_polys:
        return 0
    mask = _AreaMask(street_polys)
    offs = np.arange(AV_RES, AV_REACH + 1e-9, AV_RES)
    changed = 0
    for chain in chains(roads):
        groups = defaultdict(list)
        for ri, _ in chain:
            r = roads[ri]
            if not (r.ring or r.bridge or r.surface != "asphalt" or r.width_src == "carriageway"):
                groups[(r.priority, r.lanes, r.oneway)].append(r)
        for rs in groups.values():
            probes, tried = [], 0
            for r in rs:
                n = len(r.pts)
                idx = np.arange(6, n - 6, every)
                if not len(idx):
                    continue
                tried += len(idx)
                p, d = r.pts[idx], r.dirs()[idx]
                left = np.column_stack([-d[:, 1], d[:, 0]])
                on = mask.inside(p)
                q = p[:, None, :] + left[:, None, :] * offs[None, :, None]
                ql = mask.inside(q.reshape(-1, 2)).reshape(len(idx), -1)
                q = p[:, None, :] - left[:, None, :] * offs[None, :, None]
                qr = mask.inside(q.reshape(-1, 2)).reshape(len(idx), -1)
                out_l, out_r = ~ql, ~qr
                ok = on & out_l.any(axis=1) & out_r.any(axis=1)
                dl = offs[np.argmax(out_l, axis=1)] - AV_RES / 2
                dr = offs[np.argmax(out_r, axis=1)] - AV_RES / 2
                probes += list((dl + dr)[ok])
            if tried < 8 or len(probes) < max(6, AV_SHARE * tried):
                continue
            w = float(np.percentile(probes, AV_PCT))
            base = ROAD_CLASSES[rs[0].kind][0]
            w = float(np.clip(w, max(2.6, 0.55 * base), 1.7 * base))
            w = min(w, lane_cap(rs[0]))
            for r in rs:
                if abs(r.width - w) > 0.25:
                    changed += 1
                r.width, r.width_src = round(w, 2), "av"
    return changed


def fit_widths(roads, building_rings, clearance=0.4, min_width=3.2):
    """Narrow roads that run between buildings: OSM default widths are often wider than the gap
    between the houses (village streets), which put houses half onto the road."""
    pts = _edge_samples(building_rings)
    if not len(pts):
        return 0
    cell = 8.0
    grid = defaultdict(list)
    for k, p in enumerate(pts):
        grid[(int(p[0] // cell), int(p[1] // cell))].append(k)
    narrowed = 0
    for r in roads:
        if r.bridge or r.ring or r.width_src in ("av", "carriageway"):
            continue          # (surveyed widths are right: the houses are moved instead)
        caps = np.full(len(r.pts), np.inf)
        for i, p in enumerate(r.pts[::2]):
            cx, cy = int(p[0] // cell), int(p[1] // cell)
            near = [k for dx in (-1, 0, 1) for dy in (-1, 0, 1) for k in grid.get((cx + dx, cy + dy), ())]
            if near:
                d = np.linalg.norm(pts[near] - p, axis=1).min()
                caps[2 * i] = 2 * (d - clearance)
        tight = caps < r.width
        if tight.sum() > 0.12 * (len(r.pts) / 2) and tight.sum() >= 6:
            new = max(min_width, float(np.percentile(caps[tight], 35)))
            if new < r.width - 0.2:
                r.width = new
                narrowed += 1
    return narrowed


SURVEYED_CLEAR = 0.15      # m kept between a surveyed (swissBUILDINGS3D) wall and the carriageway edge
SURVEYED_LOW = 4.5         # m above the building's base: walls / eaves lower than this can stand in a road
SURVEYED_SHIFT = 1.5       # m: largest local sideways shift of a centreline away from a surveyed house
SURVEYED_FADE = 8.0        # m over which such a shift fades in and out (road ends stay where they are)


def _surveyed_walls(areas, step=0.5):
    """xy samples (n, 2) along the low walls and eaves of every swissBUILDINGS3D building (the real
    walls: the footprint is often a single ground triangle, metres off the walls) and along the
    outline of every OSM-only building (its walls are built on that outline)."""
    out = []
    for a in areas:
        if "building" not in a.tags or a.tags.get("building") == "roof":
            continue
        b = getattr(a, "b3d", None)
        if b is None:
            if a.outers and len(a.outers[0]) >= 3:
                out.append(_edge_samples([np.asarray(a.outers[0], float)[:, :2]], step))
            continue
        shift = np.zeros(2)
        if getattr(a, "orig", None) is not None and a.outers:
            shift = np.asarray(a.outers[0][0], float) - np.asarray(a.orig[0], float)
        base = b.base
        for poly in list(b.walls) + list(b.roofs):
            p = np.asarray(poly, float)
            if len(p) < 2 or p[:, 2].min() > base + SURVEYED_LOW:
                continue
            q = np.vstack([p, p[:1]])
            for u, v in zip(q[:-1], q[1:]):
                if min(u[2], v[2]) > base + SURVEYED_LOW:
                    continue
                ln = float(np.hypot(*(v[:2] - u[:2])))
                n = max(1, int(np.ceil(ln / step)))
                f = np.arange(n + 1) / n
                out.append(u[None, :2] + f[:, None] * (v[:2] - u[:2]) + shift)
    return np.concatenate(out) if out else np.zeros((0, 2))


def _min_width(r) -> float:
    """Narrowest carriageway a road may be fitted to between surveyed houses."""
    if r.kind == "service" or r.priority <= 3:
        return 2.6
    return max(4.5, 2.75 * max(r.lanes, 1)) if not r.oneway else max(3.0, 2.75 * max(r.lanes, 1))


def _dead_ends(roads, reach=1.5):
    """{road: {0, 1}}: its first (0) / last (1) point touches no other road (within that road's half
    width + reach). Works on the bare centre lines (before profiles)."""
    cell = 16.0
    grid = defaultdict(list)
    for ri, r in enumerate(roads):
        for k in range(0, len(r.pts)):
            grid[(int(r.pts[k, 0] // cell), int(r.pts[k, 1] // cell))].append((ri, k))
    out = {}
    for ri, r in enumerate(roads):
        if len(r.pts) < 2 or r.ring:
            continue
        free = set()
        for end, p in ((0, r.pts[0]), (1, r.pts[-1])):
            cx, cy = int(p[0] // cell), int(p[1] // cell)
            hit = False
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for oj, k in grid.get((cx + dx, cy + dy), ()):
                        if oj != ri and np.hypot(*(roads[oj].pts[k] - p)) < roads[oj].hw + reach:
                            hit = True
                            break
                    if hit:
                        break
                if hit:
                    break
            if not hit:
                free.add(end)
        if free:
            out[ri] = free
    return out


def clip_flares(roads, areas, clearance=SURVEYED_CLEAR):
    """Junction rounding (Road.flare, after profiles) never reaches into a house: the quarter circle is
    cut back to the walls. Returns the number of points clipped."""
    W = _surveyed_walls(areas)
    if not len(W):
        return 0
    cell = 16.0
    grid = defaultdict(list)
    for k, key in enumerate(map(tuple, np.floor(W / cell).astype(np.int64))):
        grid[key].append(k)
    clipped = 0
    for r in roads:
        if r.flare is None or len(r.flare) != len(r.pts):
            continue
        idx = np.flatnonzero(r.flare > 0.05)
        if not len(idx):
            continue
        d = r.dirs()
        for i in idx:
            p = r.pts[i]
            reach = r.hw + r.flare[i] + clearance + 1.0
            ks = [k for cx in range(int((p[0] - reach) // cell), int((p[0] + reach) // cell) + 1)
                  for cy in range(int((p[1] - reach) // cell), int((p[1] + reach) // cell) + 1)
                  for k in grid.get((cx, cy), ())]
            if not ks:
                continue
            v = W[ks] - p
            along = v @ d[i]
            lat = np.abs(v[:, 0] * -d[i, 1] + v[:, 1] * d[i, 0])
            m = (np.abs(along) <= 0.75) & (lat < r.hw + r.flare[i] + clearance)
            if m.any():
                room = float(lat[m].min()) - clearance - r.hw
                new = max(0.0, min(float(r.flare[i]), room))
                if new < r.flare[i] - 1e-3:
                    r.flare[i] = new
                    clipped += 1
    return clipped


def fit_surveyed(roads, areas, clearance=SURVEYED_CLEAR):
    """Real houses do not stand in roads: where a swissBUILDINGS3D wall reaches into a carriageway, the
    ROAD is too wide (OSM default / survey area incl. parking and tram space) or its OSM centre line is
    off. The piece is narrowed to clear the walls (not below _min_width), and where that is not enough
    and the other side has room, its centre line is shifted away locally (faded, ends kept: junctions
    stay connected). Runs before profiles (needs no heights). Returns the number of pieces changed."""
    W = _surveyed_walls(areas)
    if not len(W):
        return 0
    cell = 16.0
    keys = np.floor(W / cell).astype(np.int64)
    grid = defaultdict(list)
    for k, key in enumerate(map(tuple, keys)):
        grid[key].append(k)
    grid = {k: np.asarray(v) for k, v in grid.items()}
    ends = _dead_ends(roads)
    changed = 0
    for ri, r in enumerate(roads):
        if r.ring or r.bridge or r.tunnel or len(r.pts) < 3:
            continue
        lo = np.floor((r.pts.min(axis=0) - r.hw - 2) / cell).astype(int)
        hi = np.floor((r.pts.max(axis=0) + r.hw + 2) / cell).astype(int)
        idx = [grid[(cx, cy)] for cx in range(lo[0], hi[0] + 1) for cy in range(lo[1], hi[1] + 1) if (cx, cy) in grid]
        if not idx:
            continue
        Q = W[np.concatenate(idx)]
        d = r.dirs()
        left = np.column_stack([-d[:, 1], d[:, 0]])
        # nearest centreline point of every wall sample, its along / lateral offset there
        near = np.zeros(len(Q), int)
        best = np.full(len(Q), np.inf)
        for c0 in range(0, len(r.pts), 256):
            P = r.pts[c0:c0 + 256]
            dd = np.hypot(Q[:, None, 0] - P[None, :, 0], Q[:, None, 1] - P[None, :, 1])
            k = dd.argmin(axis=1)
            better = dd[np.arange(len(Q)), k] < best
            best[better], near[better] = dd[np.arange(len(Q)), k][better], c0 + k[better]
        v = Q - r.pts[near]
        along = np.einsum("ij,ij->i", v, d[near])
        lat = np.einsum("ij,ij->i", v, left[near])
        beyond = ((near == 0) & (along < 0)) | ((near == len(r.pts) - 1) & (along > 0))
        sel = (np.abs(along) <= 0.75) & ~beyond & (np.abs(lat) < r.hw + clearance)
        if not sel.any():
            continue
        # a driveway / service way that ends IN a house (the garage, a courtyard behind a gate): the way
        # stops before the wall instead (only at dead ends: a way through a passage stays connected)
        if (r.kind == "service" or r.priority <= 2) and ends.get(ri):
            block = np.zeros(len(r.pts), bool)
            block[near[sel & (np.abs(lat) < min(r.hw, 1.3) - 0.2)]] = True
            n = len(r.pts)
            lo_i, hi_i = 0, n
            if 0 in ends[ri] and block[: n // 2].any():
                lo_i = int(np.flatnonzero(block[: n // 2]).max()) + 2
            if 1 in ends[ri] and block[n // 2:].any():
                hi_i = n // 2 + int(np.flatnonzero(block[n // 2:]).min()) - 1
            if (lo_i, hi_i) != (0, n) and hi_i - lo_i >= 4:
                r.pts = r.pts[lo_i:hi_i].copy()
                r.tan = None
                changed += 1
                continue          # (the rest of the fit is left to a second pass on the shorter way)
        # per point: room to the left / right (wall distance - clearance)
        room_l = np.full(len(r.pts), np.inf)
        room_r = np.full(len(r.pts), np.inf)
        L = lat[sel]
        np.minimum.at(room_l, near[sel][L >= 0], L[L >= 0] - clearance)
        np.minimum.at(room_r, near[sel][L < 0], -L[L < 0] - clearance)
        room_l = np.minimum(room_l, r.hw + 10)
        room_r = np.minimum(room_r, r.hw + 10)
        # a wall right at the centre line: a passage through the house (or a way drawn into it), no fit
        tight = np.minimum(room_l, room_r)
        if (tight < 0.3).all():
            continue
        both = room_l + room_r
        need_w = float(np.min(np.where(both < 2 * r.hw, both, np.inf))) if (both < 2 * r.hw).any() else r.width
        wmin = min(_min_width(r), r.width)
        new_w = float(np.clip(need_w, wmin, r.width))
        hw = new_w / 2
        # what is still in the way after narrowing: shift away from the tighter side where the other has room
        shift = np.zeros(len(r.pts))
        over_l = np.maximum(hw - room_l, 0.0)               # positive: wall on the left reaches in
        over_r = np.maximum(hw - room_r, 0.0)
        want = np.where(over_l > over_r, -over_l, over_r)   # (+ = to the left)
        fits = np.where(want > 0, room_l - hw >= want, room_r - hw >= -want)
        want = np.where(fits, np.clip(want, -SURVEYED_SHIFT, SURVEYED_SHIFT), 0.0)
        if np.abs(want).max() > 0.05:
            s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(r.pts, axis=0).T))]
            env = np.zeros(len(r.pts))
            for i in np.flatnonzero(np.abs(want) > 0.05):
                w = np.clip(1.0 - (np.abs(s - s[i]) - 2.0) / SURVEYED_FADE, 0.0, 1.0)
                w = w * w * (3 - 2 * w)
                bigger = np.abs(want[i] * w) > np.abs(env)
                env[bigger] = (want[i] * w)[bigger]
            endw = np.clip(np.minimum(s, s[-1] - s) / SURVEYED_FADE, 0.0, 1.0)
            env *= endw * endw * (3 - 2 * endw)
            # the shift must not push the road into the walls on the other side
            env = np.clip(env, -np.maximum(room_r - hw, 0.0), np.maximum(room_l - hw, 0.0))
            shift = env
        if new_w < r.width - 0.05 or np.abs(shift).max() > 0.05:
            r.width = new_w
            if np.abs(shift).max() > 0.05:
                r.pts = r.pts + left * shift[:, None]
                r.tan = None
            changed += 1
    return changed


def push_buildings(areas, roads, index, clearance=0.3):
    """Move building footprints that still overlap a carriageway out of it; drop the ones that sit
    on the road (mapping errors). Returns (moved, dropped)."""
    moved = dropped = 0
    keep = []
    for a in areas:
        if "building" not in a.tags or not a.outers:
            keep.append(a)
            continue
        ring = a.outers[0]
        lo, hi = ring.min(axis=0), ring.max(axis=0)
        worst, push = 0.0, np.zeros(2)
        # along the walls, not only at the corners: a wall crossing a lane between two corners
        # outside it stood 1.25 m in the route (Glarus old town)
        probe = _edge_samples([ring[:-1] if np.allclose(ring[0], ring[-1]) else ring], 0.5)
        surveyed = getattr(a, "b3d", None) is not None
        # a surveyed 3D building is real: a service way / parking aisle / passage drawn into it is the
        # mapping error, never the house (the Migros centre, a 73 m Hochhaus and Basel's 108 m tower
        # were deleted by a parking aisle reaching into them)
        pairs = [(ri, si) for ri, si in index.near(lo[0], lo[1], hi[0], hi[1])
                 if not roads[ri].bridge and (roads[ri].keep[si] or roads[ri].keep[si + 1])
                 and not (surveyed and (roads[ri].kind == "service" or roads[ri].priority <= 2))]
        if pairs:
            # all segments at once: per segment the deepest ring point; the first segment with the
            # largest penetration (point within the segment's length) wins, as the old loop did
            A = np.array([roads[ri].pts[si] for ri, si in pairs])
            B = np.array([roads[ri].pts[si + 1] for ri, si in pairs])
            t, dist, off = _project_many(probe, A, B)
            # (+ the skirt: it is drivable and drawn)
            pen = np.array([roads[ri].hw for ri, _ in pairs]) + SKIRT + clearance - dist
            k = pen.argmax(axis=0)
            col = np.arange(len(pairs))
            pk, tk = pen[k, col], t[k, col]
            ok = (pk > 0) & (tk > 0) & (tk < 1)
            if ok.any():
                j = int(np.argmax(np.where(ok, pk, -np.inf)))
                ri, si = pairs[j]
                r = roads[ri]
                seg = r.pts[si + 1] - r.pts[si]
                nrm = np.array([-seg[1], seg[0]]) / max(np.linalg.norm(seg), 1e-9)
                side = np.sign(off[k[j], j]) or 1.0
                worst, push = float(pk[j]), nrm * side * (pk[j] + 0.05)
                width = r.width
        if worst <= 0:
            keep.append(a)
        elif worst > 0.45 * width and not surveyed:
            dropped += 1
        elif surveyed and worst > 0.45 * width:
            keep.append(a)                # (a road through a surveyed house is a passage under it)
        else:
            a.outers = [ring + push] + list(a.outers[1:])
            keep.append(a)
            moved += 1
    areas[:] = keep
    return moved, dropped


def _runs(mask):
    runs, start = [], None
    for i, ok in enumerate(mask):
        if ok and start is None:
            start = i
        elif not ok and start is not None:
            runs.append(slice(start, i))
            start = None
    if start is not None:
        runs.append(slice(start, len(mask)))
    return runs


# -- spatial index over road segments -----------------------------------------
class SegmentIndex:
    CELL = 32.0

    def __init__(self, roads, bridges=False, tunnels=False):
        # bridges=True: bridge decks too (not tunnels), for objects that must keep off every surface
        # a car drives on (trees grew through a bridge deck: they only looked at ground roads)
        self.roads = roads
        self.bridges = bridges
        self.cells = defaultdict(list)
        for ri, r in enumerate(roads):
            if (r.bridge and not (tunnels and r.tunnel)) and (not bridges or r.tunnel):
                continue
            reach = r.hw + SKIRT + 6.0
            for si in range(len(r.pts) - 1):
                lo = np.minimum(r.pts[si], r.pts[si + 1]) - reach
                hi = np.maximum(r.pts[si], r.pts[si + 1]) + reach
                for cx in range(int(lo[0] // self.CELL), int(hi[0] // self.CELL) + 1):
                    for cy in range(int(lo[1] // self.CELL), int(hi[1] // self.CELL) + 1):
                        self.cells[(cx, cy)].append((ri, si))

    def with_bridges(self):
        """The same roads with the bridge decks (built once, kept): decks are laid onto each other."""
        if getattr(self, "bridges", False):
            return self
        if getattr(self, "_wb", None) is None:
            self._wb = SegmentIndex(self.roads, bridges=True)
        return self._wb

    def near(self, xmin, ymin, xmax, ymax):
        out = set()
        for cx in range(int(xmin // self.CELL), int(xmax // self.CELL) + 1):
            for cy in range(int(ymin // self.CELL), int(ymax // self.CELL) + 1):
                out.update(self.cells.get((cx, cy), ()))
        return sorted(out)


def _project(p, a, b):
    if native.lib is not None:
        return native.project(p, a, b)
    d = b - a
    dd = float(d @ d) or 1e-12
    t = np.clip(((p[..., 0] - a[0]) * d[0] + (p[..., 1] - a[1]) * d[1]) / dd, 0.0, 1.0)
    qx, qy = a[0] + t * d[0], a[1] + t * d[1]
    # Signed lateral offset: positive to the left of the travel direction.
    off = ((p[..., 1] - qy) * d[0] - (p[..., 0] - qx) * d[1]) / np.sqrt(dd)
    return t, np.hypot(p[..., 0] - qx, p[..., 1] - qy), off


def _project_many(p, a, b):
    """_project of points p (n, 2) on S segments a -> b ((S, 2) each) at once: t, dist, off (n, S).
    Same arithmetic as _project, so results are identical."""
    if native.lib is not None:
        return native.project_many(p, a, b)
    d = b - a
    dd = (d * d).sum(axis=1)
    dd = np.where(dd == 0, 1e-12, dd)
    px, py = p[:, 0:1], p[:, 1:2]
    t = np.clip(((px - a[:, 0]) * d[:, 0] + (py - a[:, 1]) * d[:, 1]) / dd, 0.0, 1.0)
    qx, qy = a[:, 0] + t * d[:, 0], a[:, 1] + t * d[:, 1]
    off = ((py - qy) * d[:, 0] - (px - qx) * d[:, 1]) / np.sqrt(dd)
    return t, np.hypot(px - qx, py - qy), off


class _Segs:
    """Candidate segments (road, segment) as arrays: ends a, b, half width hw, flare at both ends
    f0/f1 (0 without flare), rank."""

    def __init__(self, roads, pairs):
        self.pairs = pairs
        n = len(pairs)
        self.a, self.b = np.zeros((n, 2)), np.zeros((n, 2))
        self.hw, self.f0, self.f1, self.rank = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        self.flared = np.zeros(n, bool)
        if not n:
            return
        arr = np.asarray(pairs, np.int64).reshape(-1, 2)
        order = np.argsort(arr[:, 0], kind="stable")
        cut = np.flatnonzero(np.diff(arr[order, 0])) + 1
        for grp in np.split(order, cut):            # one road at a time, filled by index
            o = roads[int(arr[grp[0], 0])]
            si = arr[grp, 1]
            self.a[grp], self.b[grp] = o.pts[si], o.pts[si + 1]
            self.hw[grp], self.rank[grp] = o.hw, o.rank
            if o.flare is not None:
                self.f0[grp], self.f1[grp], self.flared[grp] = o.flare[si], o.flare[si + 1], True

    def chunks(self, pts, budget=1_500_000):
        """(start, stop) of point chunks so that points x segments stays within budget."""
        step = max(1, budget // max(1, len(self.pairs)))
        return [(c, min(c + step, len(pts))) for c in range(0, len(pts), step)]

    def half_width(self, t):
        """o.hw + flare along the segment, as in the per-segment code (hw + 0.0 without flare)."""
        return self.hw + np.where(self.flared, self.f0 * (1 - t) + self.f1 * t, 0.0)


def _owner_pick(segs, t, dist, margin):
    """For each point the segment of the most important road whose carriageway (+ margin) covers
    it, and of equal rank the nearest (the first on a tie, as the sequential loops did): (rows, col)."""
    ohw = segs.half_width(t)
    ok = dist < ohw + margin
    rk = np.where(ok, segs.rank, -np.inf)
    rmax = rk.max(axis=1)
    rows = np.flatnonzero(ok.any(axis=1))
    if not len(rows):
        return rows, rows, ohw
    cand = ok[rows] & (segs.rank == rmax[rows, None])
    col = np.where(cand, dist[rows], np.inf).argmin(axis=1)
    return rows, col, ohw


# Shortest height wave (m) a road keeps, by priority: shorter bumps are smoothed out. Fast roads
# get long vertical curves (crest radius of several hundred metres), tracks follow the ground.
PROFILE_WAVE = {10: 150, 9: 140, 8: 130, 7: 120, 6: 90, 5: 70, 4: 55, 3: 45, 2: 32, 1: 24}


def whittaker(d: np.ndarray, lam: float, w: np.ndarray | None = None) -> np.ndarray:
    """Smooth d by solving (W + lam D2'D2) z = W d (second-difference penalty).

    Unlike a moving average it keeps the slope at the ends, so pieces of one road joined end to end
    meet without a kink. The system is pentadiagonal and solved with a banded LDL' in O(n)."""
    n = len(d)
    if n < 4 or lam <= 0:
        return np.asarray(d, float).copy()
    w = np.ones(n) if w is None else np.asarray(w, float)
    a0 = np.full(n, 6.0)
    a0[[0, -1]], a0[[1, -2]] = 1.0, 5.0
    a1 = np.full(n - 1, -4.0)
    a1[[0, -1]] = -2.0
    A0, A1, A2 = (w + lam * a0).tolist(), (lam * a1).tolist(), [lam] * (n - 2)
    b = (w * d).tolist()
    dd, e, f = [0.0] * n, [0.0] * n, [0.0] * n
    for i in range(n):
        if i >= 2:
            f[i] = A2[i - 2] / dd[i - 2]
        if i >= 1:
            e[i] = (A1[i - 1] - (f[i] * e[i - 1] * dd[i - 2] if i >= 2 else 0.0)) / dd[i - 1]
        dd[i] = A0[i] - e[i] * e[i] * (dd[i - 1] if i >= 1 else 0.0) - f[i] * f[i] * (dd[i - 2] if i >= 2 else 0.0)
    y = [0.0] * n
    for i in range(n):
        y[i] = b[i] - (e[i] * y[i - 1] if i >= 1 else 0.0) - (f[i] * y[i - 2] if i >= 2 else 0.0)
    z = [0.0] * n
    for i in range(n - 1, -1, -1):
        z[i] = y[i] / dd[i] - (e[i + 1] * z[i + 1] if i + 1 < n else 0.0) - (f[i + 2] * z[i + 2] if i + 2 < n else 0.0)
    return np.array(z)


def chains(roads, tol=0.3):
    """Group roads that continue each other end to end (same street split into OSM pieces).

    Returns lists of (road index, reversed?) in driving order. At a node every road end pairs with
    at most one other end that carries on in roughly the same direction, preferring the route,
    then the same name, then the same class, then the straightest continuation."""
    ends = []   # (road index, end 0/1, point, outward direction)
    for ri, r in enumerate(roads):
        if len(r.pts) < 2:
            continue
        for end, (p, q) in ((0, (r.pts[0], r.pts[1])), (1, (r.pts[-1], r.pts[-2]))):
            d = p - q
            ends.append((ri, end, p, d / max(np.linalg.norm(d), 1e-9)))
    buckets = defaultdict(list)
    for k, (_, _, p, _) in enumerate(ends):
        buckets[(int(p[0] // 2), int(p[1] // 2))].append(k)
    cand = []
    for k, (ri, ei, p, d) in enumerate(ends):
        bx, by = int(p[0] // 2), int(p[1] // 2)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for m in buckets.get((bx + dx, by + dy), ()):
                    rj, ej, q, g = ends[m]
                    if m <= k or rj == ri or np.linalg.norm(p - q) > tol:
                        continue
                    c = float(d @ g)            # outward directions: -1 = straight on
                    if c > -0.75:
                        continue
                    a, b = roads[ri], roads[rj]
                    score = (2.0 * (a.on_route and b.on_route) + 1.0 * (bool(a.name) and a.name == b.name)
                             + 0.5 * (a.kind == b.kind) - c)
                    cand.append((score, k, m))
    partner = {}
    for _, k, m in sorted(cand, reverse=True):
        if k not in partner and m not in partner:
            partner[k], partner[m] = m, k
    end_id = {(ri, ei): k for k, (ri, ei, _, _) in enumerate(ends)}

    def neighbour(ri, end):
        """(road, its end) joined to this end of road ri, or None."""
        k = end_id.get((ri, end))
        if k is None or k not in partner:
            return None
        rj, ej, _, _ = ends[partner[k]]
        return rj, ej

    seen, out = set(), []
    for start, r in enumerate(roads):
        if start in seen or len(r.pts) < 2:
            continue
        # Walk backwards to the first piece (a road traversed forwards is entered at its end 0).
        ri, rev, guard = start, False, set()
        while ri not in guard:
            guard.add(ri)
            nb = neighbour(ri, 1 if rev else 0)
            if nb is None or nb[0] in seen or nb[0] in guard:
                break
            ri, rev = nb[0], nb[1] == 0      # we enter the previous piece's leaving end
        seq = []
        while ri not in seen:
            seen.add(ri)
            seq.append((ri, rev))
            nb = neighbour(ri, 0 if rev else 1)
            if nb is None:
                break
            ri, rev = nb[0], nb[1] == 1      # entering at end 1 means walking it backwards
        out.append(seq)
    return out


def _raw_z(r, dem):
    offs = np.array([(0, 0), (1.5, 0), (-1.5, 0), (0, 1.5), (0, -1.5)])
    p = r.pts[:, None, :] + offs[None, :, :]
    z = np.nanmean(dem.sample(p[..., 0], p[..., 1]), axis=1)
    if np.isnan(z).all():
        z[:] = 0.0
    elif np.isnan(z).any():
        idx = np.arange(len(z))
        z = np.interp(idx, idx[~np.isnan(z)], z[~np.isnan(z)])
    return z


DECK_MIN, DECK_MAX = 2.0, 45.0     # a surface-model height this far above the terrain is a bridge deck


def deck_heights(r, dem, deck, low=False):
    """Deck height of a bridge way from the surface model (swissSURFACE3D: the top of whatever stands
    there, here the deck itself), median of three samples across the carriageway; NaN where the
    surface is not clearly above the terrain (a low bridge over a brook, trees, a gap).
    low=True also returns where the surface lies flat ON the terrain (the end of a ramp)."""
    d = r.dirs()
    left = np.column_stack([-d[:, 1], d[:, 0]])
    offs = (-0.45 * r.hw, 0.0, 0.45 * r.hw)
    p = np.stack([r.pts + left * o for o in offs], axis=1)
    s = np.asarray(deck(p[..., 0], p[..., 1]), float)
    top = np.nanmedian(s, axis=1)
    # a deck is flat across (crown and banking a few cm); tree crowns over a bridge are not
    flat = (np.nanmax(s, axis=1) - np.nanmin(s, axis=1)) < 0.5
    ground = np.nanmin(np.asarray(dem.sample(p[..., 0], p[..., 1]), float), axis=1)
    lift = top - ground
    out = np.where((lift > DECK_MIN) & (lift < DECK_MAX) & flat, top, np.nan)
    return (out, flat & (lift < 0.6)) if low else out


def trim_loose_ends(roads, index, log=print, reach=12.0):
    """A small way that ends beside or on another road LEVEL_MIN or more above or below it has no junction
    there (its OSM end lies at a wall): it stops where it is clear of the other carriageway. Ends that
    another way continues from are left alone. Returns the number of ends cut back."""
    ends = [(k, e, r.pts[e]) for k, r in enumerate(roads) if r.z is not None and len(r.pts) > 1 for e in (0, -1)]
    P = np.array([p for _, _, p in ends]) if ends else np.zeros((0, 2))
    count = 0
    for ri, r in enumerate(roads):
        if r.priority > 4 or r.on_route or r.bridge or r.tunnel or r.ring or r.z is None or len(r.pts) < 8:
            continue
        n = len(r.pts)
        for e in (0, -1):
            p = r.pts[e]
            near = np.flatnonzero(np.hypot(*(P - p).T) < 1.0)
            if any(ends[k][0] != ri and abs(roads[ends[k][0]].z[ends[k][1]] - r.z[e]) < 1.0 for k in near):
                continue
            m = min(int(reach / STEP), n // 2)
            idx = np.arange(m) if e == 0 else np.arange(n - 1, n - 1 - m, -1)
            bad = np.zeros(m, bool)
            q = r.pts[idx]
            lo, hi = q.min(axis=0) - 12, q.max(axis=0) + 12
            for oj in {o for o, _ in index.near(lo[0], lo[1], hi[0], hi[1])}:
                o = roads[oj]
                if oj == ri or oj in r.linked or o.z is None or o.tunnel or o.bridge or len(o.pts) < 2 \
                        or _key(roads, oj) < _key(roads, ri):
                    continue
                t, dist, off = _project_many(q, o.pts[:-1], o.pts[1:])
                si = dist.argmin(axis=1)
                dd = dist[np.arange(m), si]
                dz = np.abs(_surface_at_pts(o, q) - r.z[idx])
                over = (dd < o.hw + r.hw) & (dz >= LEVEL_MIN) & (dz < CLEAR)
                if over.any() and not ((dd < o.hw) & (dz < 0.3)).any():     # (it does join that road)
                    bad |= over
            if not bad.any():
                continue
            cut = idx[:int(np.flatnonzero(bad).max()) + 2]
            if r.keep is None:
                r.keep = np.ones(n, bool)
            r.keep = r.keep.copy()
            r.keep[cut] = False
            count += 1
    if count:
        log(f"Roads: {count} dead ends at a wall cut back from the road above or below")
    return count


BRIDGE_FACE = 2.5      # m: the terrain model jumps up at least this much at the face of a bridge left in it
FACE_RUN = 5           # ... within this many metres along the road
UNDER_LEN = 90         # m: longest stretch under a bridge (a whole station's tracks)


def level_under_bridges(P, d, lines):
    """The terrain model keeps some wide railway bridges: the road passing under them climbed the 5 m high
    "hill" and crossed the tracks on the bridge (in a test town). Where a bridge line crosses the
    road (points P, 1 m apart, terrain heights d) and the terrain has a steep face on both sides with the
    road at about the same height before and behind, the road runs on straight between the two feet.
    Returns (heights, number of bridges' stretches levelled)."""
    n = len(d)
    if n < 6 or not lines:
        return d, 0
    lo, hi = P.min(axis=0) - 1.0, P.max(axis=0) + 1.0
    hits = []
    for q in lines:
        q = np.asarray(q, float)
        a, b = q[:-1], q[1:]
        near = ((np.minimum(a, b) <= hi) & (np.maximum(a, b) >= lo)).all(axis=1)
        for a_, b_ in zip(a[near], b[near]):
            v = b_ - a_
            L2 = float(v @ v)
            if L2 < 1e-6:
                continue
            t = np.clip((P - a_) @ v / L2, 0.0, 1.0)
            dist = np.linalg.norm(P - a_ - t[:, None] * v, axis=1)
            k = int(dist.argmin())
            u = P[min(k + 1, n - 1)] - P[max(k - 1, 0)]
            across = abs(u[0] * v[1] - u[1] * v[0]) / max(np.linalg.norm(u) * np.sqrt(L2), 1e-9)
            if dist[k] < 1.0 and across > 0.4:
                hits.append(k)
    out, done, count = d, np.zeros(n, bool), 0

    def foot(k, step):
        for m in range(1, UNDER_LEN):
            i = k + step * m
            j = i + step * FACE_RUN
            if not (0 <= i < n):
                return None
            j = min(max(j, 0), n - 1)
            if d[i] - d[j] >= BRIDGE_FACE and d[k] - d[j] >= BRIDGE_FACE:
                # on down to the foot of the face
                while 0 <= j + step < n and d[j] - d[j + step] > 0.15:
                    j += step
                return j
        return None
    for k in sorted(set(hits)):
        if done[k]:
            continue
        a, b = foot(k, -1), foot(k, 1)
        if a is None or b is None or b - a > UNDER_LEN or abs(d[a] - d[b]) > 1.5 + 0.08 * (b - a):
            continue
        if out is d:
            out = d.copy()
        out[a:b + 1] = np.linspace(d[a], d[b], b - a + 1)
        done[a:b + 1] = True
        count += 1
    return out, count


def profiles(roads, dem, log=print, deck=None, rail_bridges=()):
    """Height profiles from the 0.5 m DTM, smoothed along whole streets (not per OSM piece, which
    left kinks where pieces meet on a slope); then junction pinning and trimming.

    deck(x, y): the surface model. Bridge decks take their height from it where it stands clearly
    above the terrain (a city flyover such as Zürich's Hardbrücke runs 8 m over the rail yard; a
    spline between its ramps put it on the ground). Elsewhere bridges get no data weight and the
    profile runs on smoothly between the roads on both sides."""
    extended = _extend_ends(roads, dem=dem)
    raw = {ri: _raw_z(r, dem) for ri, r in enumerate(roads)}
    decks = {}
    if deck is not None:
        for ri, r in enumerate(roads):
            if r.bridge and not r.tunnel and len(r.pts) >= 2:
                dz, on_ground = deck_heights(r, dem, deck, low=True)
                if np.isfinite(dz).sum() >= max(2, 0.3 * len(dz)):
                    # a lone outlier (a lamp post, a truck) is no deck: median filter over 5 samples
                    k = np.flatnonzero(np.isfinite(dz))
                    med = np.array([np.median(dz[k[max(0, i - 2):i + 3]]) for i in range(len(k))])
                    good = np.abs(dz[k] - med) < 0.6
                    dz2 = np.full(len(dz), np.nan)
                    dz2[k[good]] = dz[k[good]]
                    if np.isfinite(dz2).sum() >= 2:
                        # where the ramp already lies on the ground the terrain is its height
                        dz2 = np.where(np.isnan(dz2) & on_ground, raw[ri], dz2)
                        decks[ri] = dz2
                        raw[ri] = np.where(np.isfinite(dz2), dz2, raw[ri])
        if decks:
            log(f"Bridges: {len(decks)} decks at their surveyed height (surface model)")
    # A "bridge" with no valley under it (the ground along it is not lower than the line between its
    # ends, somewhere even well above it: a service road tagged bridge in a garage or between
    # buildings) ran as a free spline through the hill, up to 3.4 m under the terrain: such a way is
    # an ordinary road on the ground.
    for ri, r in enumerate(roads):
        if not r.bridge or r.tunnel or len(r.pts) < 3 or ri in decks:
            continue
        d = raw[ri]
        line = np.linspace(d[0], d[-1], len(d))
        if np.max(d - line) > 0.5 and np.min(d - line) > -1.0:
            r.bridge = False
    joints = []
    n_under = 0
    seqs = chains(roads)
    for chain in seqs:
        _mitre(roads, chain)
        _street(roads, chain)
        joints += list(zip(chain[:-1], chain[1:]))
        if all(roads[ri].bridge and ri not in decks for ri, _ in chain):
            continue            # a bridge on its own: straight between its neighbours (_bridges)
        parts = [raw[ri][::-1] if rev else raw[ri] for ri, rev in chain]
        # Bridges and tunnels have no usable ground (the DTM shows the valley or the hill): they get
        # no data weight, so the profile runs on smoothly with the slopes of the road on both sides;
        # deck heights from the surface model count fully.
        def _w(ri, n):
            if ri in decks:
                w = np.where(np.isfinite(decks[ri]), 1.0, 1e-6)
                return w
            return np.full(n, 1e-6 if roads[ri].bridge else 1.0)
        wparts = [(_w(ri, len(p))[::-1] if rev else _w(ri, len(p))) for (ri, rev), p in zip(chain, parts)]
        # Shared end points appear twice; drop the duplicate when joining.
        d = np.concatenate([parts[0]] + [p[1:] for p in parts[1:]])
        wt = np.concatenate([wparts[0]] + [p[1:] for p in wparts[1:]])
        if rail_bridges and not all(roads[ri].bridge or roads[ri].tunnel for ri, _ in chain):
            pp = [roads[ri].pts[::-1] if rev else roads[ri].pts for ri, rev in chain]
            d, k_ = level_under_bridges(np.concatenate([pp[0]] + [q[1:] for q in pp[1:]]), d, rail_bridges)
            n_under += k_
        prio = max(roads[ri].priority + (2 if roads[ri].on_route else 0) for ri, _ in chain)
        wave = PROFILE_WAVE[min(10, max(1, prio))] / STEP
        lam = (wave / (2 * np.pi)) ** 4
        pp = [roads[ri].pts[::-1] if rev else roads[ri].pts for ri, rev in chain]
        P = np.concatenate([pp[0]] + [q[1:] for q in pp[1:]])
        if len(P) > 8 and np.linalg.norm(P[0] - P[-1]) < 0.5:
            # A closed loop (a roundabout is one closed way): smoothed as an open line its start and
            # end, the same spot, got different heights (a step of up to 0.8 m in the ring).
            if all(roads[ri].ring for ri, _ in chain):
                # roundabout: one tilted plane through the ground under it (clean, like a real one)
                A = np.column_stack([np.ones(len(P)), P[:, 0] - P[:, 0].mean(), P[:, 1] - P[:, 1].mean()])
                coef, *_ = np.linalg.lstsq(A * wt[:, None], d * wt, rcond=None)
                z = A @ coef
            else:
                n = len(d) - 1
                z = whittaker(np.tile(d[:-1], 3), lam, np.tile(wt[:-1], 3))[n:2 * n]
                z = np.r_[z, z[0]]
        else:
            z = whittaker(d, lam, wt)
        for (ri, _), (rj, _) in zip(chain[:-1], chain[1:]):
            roads[ri].linked += (rj,)
            roads[rj].linked += (ri,)
        # Pieces of the same street a few metres apart along it count as linked too: across a short
        # link piece (3 m between two junction nodes) the next piece's carriageway touched the one
        # before, which was then pinned to it as if it were another road (a 16 cm ledge on the route).
        lens = [float(np.sum(np.linalg.norm(np.diff(roads[ri].pts, axis=0), axis=1))) for ri, _ in chain]
        ends = np.cumsum(lens)
        for x, (ri, _) in enumerate(chain):
            for y in range(x + 2, len(chain)):
                if ends[y - 1] - ends[x] > LINK_NEAR:
                    break
                rj = chain[y][0]
                if rj not in roads[ri].linked:
                    roads[ri].linked += (rj,)
                    roads[rj].linked += (ri,)
        k = 0
        for (ri, rev), p in zip(chain, parts):
            seg = z[k:k + len(p)]
            roads[ri].z = seg[::-1].copy() if rev else seg.copy()
            k += len(p) - 1
    n_less = _through(roads, seqs)
    if n_less:
        log(f"Roads: {n_less} streets end on one of their class and give way to it")
    if n_under:
        log(f"Roads: {n_under} stretches under railway bridges kept low (the terrain model shows the bridge)")
    # Every roundabout (also one drawn as several OSM ways) is one tilted plane: no step where its
    # pieces meet, and the island plane (islands) is the same plane.
    for ids in _ring_groups(roads):
        P = np.concatenate([roads[ri].pts for ri in ids])
        d = np.concatenate([raw[ri] for ri in ids])
        c = P.mean(axis=0)
        A = np.column_stack([np.ones(len(P)), P[:, 0] - c[0], P[:, 1] - c[1]])
        coef = np.linalg.lstsq(A, d, rcond=None)[0]
        for ri in ids:
            q = roads[ri].pts
            roads[ri].z = coef[0] + coef[1] * (q[:, 0] - c[0]) + coef[2] * (q[:, 1] - c[1])
    banked = superelevate(roads)
    index = SegmentIndex(roads)
    _pin_junctions(roads, index)
    _bridges(roads, index, dem)
    _flares(roads, index)
    tapered = _taper(roads, joints)
    # Street by street, most important first: every pass for a street runs only once the streets
    # it joins are final (pass by pass over all roads, a later pass moved an owner after the roads
    # joining it had been laid onto it: steps at the junction).
    levelled = eased = tilted = 0
    for seq in sorted(seqs, key=lambda q: max(_key(roads, k) for k, _ in q), reverse=True):
        only = [k for k, _ in seq]
        levelled += _overlap_pin(roads, index, only=only)
        eased += _mouths(roads, index, only=only)
        levelled += _touch_pin(roads, index, only=only)
        tilted += _tilts(roads, index, only=only)
    # decks last: joined to what they meet, then lifted wherever they cross a road too low
    every = SegmentIndex(roads, bridges=True)
    joined = _deck_joints(roads, every)
    grouped = deck_groups(roads, every)
    n_lift, max_lift, n_short = deck_clearance(roads, every)
    if n_lift:          # (a lifted deck: the decks beside it follow)
        grouped += deck_groups(roads, every)
    n_net = tunnel_nodes(roads)
    if n_net:
        log(f"Tunnels: {n_net} pieces brought to one height where they meet underground")
    n_low, max_low, _ = tunnel_clearance(roads, every)
    if n_low:
        log(f"Tunnels: {n_low} tunnels lowered for {TUNNEL_COVER:.1f} m under the street above (up to {max_low:.1f} m)")
    n_fork = tunnel_forks(roads)
    if n_fork:
        log(f"Tunnels: {n_fork} tubes kept at the height of the tube they fork from")
    if joined or n_lift or n_short or grouped:
        log(f"Bridges: {joined} deck ends joined to the surface they meet, {grouped} decks laid onto the deck "
            f"or street beside them, {n_lift} decks lifted for "
            f"{CLEAR:.1f} m headroom (up to {max_lift:.1f} m)"
            + (f", {n_short} crossings too close to the deck ends to lift fully" if n_short else ""))
    # last: no sudden change of grade along any street; the roads joining a street that moved follow it
    breaks = 0
    for seq in sorted(seqs, key=lambda q: max(_key(roads, k) for k, _ in q), reverse=True):
        only = [k for k, _ in seq if roads[k].z is not None]
        if only:
            _overlap_pin(roads, index, only=only)
            breaks += ease_breaks(roads, only=only, index=every)
    if breaks:
        log(f"Roads: {breaks} sudden changes of grade eased")
    n_wide = ease_widths(roads)
    n_deck = cut_on_decks(roads, every)
    if n_wide or n_deck:
        log(f"Bridges: {n_wide} pieces widened gradually, {n_deck} points of ramps and links end at the deck they join")
    n_under = cut_under_decks(roads, every)
    if n_under:
        log(f"Bridges: {n_under} ways end at a bridge they pass under (no room for them there)")
    log(f"Roads: {len(roads)} sections, {sum(len(r.pts) for r in roads) * STEP / 1000:.1f} km; "
        f"{extended} ends carried into the road they meet, {levelled} overlaps levelled, "
        f"{tilted} junction approaches tilted to the road they join, {eased} junction mouths eased, "
        f"{tapered} width changes eased, {banked / 1000:.1f} km of curves superelevated")
    return index


def _extend_ends(roads, reach=3.0, max_len=8.0, dem=None):
    """Carry road ends that stop just short of another road (OSM end node on its kerb line or a few
    decimetres off) on into its carriageway, so they are pinned to it: no gap, no height step."""
    index = SegmentIndex(roads)
    joined = set()                      # ends that continue another piece of the same street
    for seq in chains(roads):
        for k, (ri, rev) in enumerate(seq):
            if k > 0:
                joined.add((ri, 1 if rev else 0))
            if k < len(seq) - 1:
                joined.add((ri, 0 if rev else 1))
    count = 0
    for ri, r in enumerate(roads):
        if r.bridge or r.ring or len(r.pts) < 3:
            continue
        for end in (0, 1):
            if (ri, end) in joined:
                continue
            p, q = (r.pts[0], r.pts[1]) if end == 0 else (r.pts[-1], r.pts[-2])
            d = (p - q) / max(float(np.linalg.norm(p - q)), 1e-9)
            near = defaultdict(list)
            for oj, si in index.near(p[0] - reach, p[1] - reach, p[0] + reach, p[1] + reach):
                if oj != ri and roads[oj].rank >= r.rank:
                    near[oj].append(si)
            best = None
            for oj, segs in near.items():
                o = roads[oj]
                dist = lambda x: min(_project(x[None, :], o.pts[k], o.pts[k + 1])[1][0] for k in segs)  # noqa: E731
                if not o.hw - 0.2 <= dist(p) <= o.hw + reach:
                    continue           # already on it (pinned anyway) or too far away
                deep = max(0.5 * o.hw, o.hw - 1.5)
                for s in np.arange(STEP, max_len + 1e-9, STEP):
                    if dist(p + d * s) < deep:
                        if best is None or s < best:
                            best = s
                        break
            if best is None:
                continue
            add = p + d * (np.arange(1, int(np.ceil(best / STEP)) + 1) * STEP)[:, None]
            if dem is not None:      # a wall between them: the way ends above or below the road
                q = np.vstack([p, add[-1]])
                zz = np.asarray(dem.sample(q[:, 0], q[:, 1]), float)
                if abs(zz[1] - zz[0]) >= LEVEL_MIN:
                    continue
            r.pts = np.vstack([add[::-1], r.pts]) if end == 0 else np.vstack([r.pts, add])
            r.tan = None
            count += 1
    return count


def _street(roads, chain):
    """Street-level rank data and a continuous texture coordinate along the chain (no visible
    restart of the asphalt texture and the dashes where one OSM piece ends and the next begins)."""
    pri = max(roads[ri].priority for ri, _ in chain)
    lengths = [float(np.sum(np.linalg.norm(np.diff(roads[ri].pts, axis=0), axis=1))) for ri, _ in chain]
    total = sum(lengths)
    # (its usual width: with the widest piece a two-lane ramp with one wide spot somewhere outranked the
    # three-lane bridge it joins, and its lines ran across the main lanes)
    w = np.array([roads[ri].width for ri, _ in chain])
    order = np.argsort(w)
    cum = np.cumsum(np.array(lengths)[order])
    width = float(w[order][min(np.searchsorted(cum, cum[-1] / 2), len(w) - 1)])
    d = 0.0
    for (ri, rev), length in zip(chain, lengths):
        roads[ri].street = (pri, width, total)
        roads[ri].chain = chain
        roads[ri].uv = (d + length, -1.0) if rev else (d, 1.0)
        d += length


THROUGH_LESS = 0.5     # classes a street loses when it ends on one of its class that runs on


def _through(roads, seqs) -> int:
    """The street that runs straight on owns the junction: one that ENDS on a street of its own class gives way to
    it, however long or wide it is. Returns the number of streets put behind."""
    seqs = [q for q in seqs if roads[q[0][0]].street is not None]
    lines = [np.concatenate([roads[ri].pts[::-1] if rev else roads[ri].pts for ri, rev in q]) for q in seqs]
    cells = defaultdict(list)
    for k, P in enumerate(lines):
        if np.linalg.norm(P[0] - P[-1]) < 0.5:
            continue
        inner = (np.linalg.norm(P - P[0], axis=1) > 8.0) & (np.linalg.norm(P - P[-1], axis=1) > 8.0)
        for q in np.flatnonzero(inner):
            cells[(int(P[q, 0] // 4), int(P[q, 1] // 4))].append((k, P[q]))
    behind = set()
    for k, P in enumerate(lines):
        pri = roads[seqs[k][0][0]].street[0]
        for e in (P[0], P[-1]):
            cx, cy = int(e[0] // 4), int(e[1] // 4)
            for ix in (-1, 0, 1):
                for iy in (-1, 0, 1):
                    for j, q in cells.get((cx + ix, cy + iy), ()):
                        if j != k and roads[seqs[j][0][0]].street[0] == pri and np.hypot(*(q - e)) < 1.6:
                            behind.add(k)
    for k in behind:
        for ri, _ in seqs[k]:
            pri, width, total = roads[ri].street
            roads[ri].street = (pri - THROUGH_LESS, width, total)
    return len(behind)


LANE_EASE = 0.055      # the painted edge moves sideways by at most this much per metre along a street
LANE_SOFT = 4.0        # and starts and ends that move gently (m)


def ease_lanes(roads) -> int:
    """Where a street changes its width from one piece to the next its painted lines run gradually into each other
    (Road.lane_hw) instead of jumping sideways at the joint. The wider piece narrows towards the narrower one: there is
    asphalt under every line. Returns the pieces changed."""
    n = 0
    for r in roads:
        r.lane_hw = None
    for chain in chains(roads):
        if len(chain) < 2:
            continue
        hw = np.concatenate([np.full(len(roads[ri].pts), roads[ri].hw) for ri, _ in chain])
        if np.ptp(hw) < 0.04 or any(roads[ri].ring for ri, _ in chain):
            continue
        P = np.concatenate([roads[ri].pts[::-1] if rev else roads[ri].pts for ri, rev in chain])
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        lane = hw.copy()
        for i in range(1, len(lane)):
            lane[i] = min(lane[i], lane[i - 1] + LANE_EASE * (s[i] - s[i - 1]))
        for i in range(len(lane) - 2, -1, -1):
            lane[i] = min(lane[i], lane[i + 1] + LANE_EASE * (s[i + 1] - s[i]))
        lane = np.minimum(smooth_1d(lane, LANE_SOFT / STEP), hw)
        k = 0
        for ri, rev in chain:
            m = len(roads[ri].pts)
            part = lane[k:k + m]
            k += m
            if roads[ri].hw - part.min() > 0.02:
                roads[ri].lane_hw = part[::-1].copy() if rev else part.copy()
                n += 1
    return n


def _mitre(roads, chain):
    """Shared direction at the joints of one street's pieces (see Road.dirs)."""
    for (ri, rv), (rj, rw) in zip(chain[:-1], chain[1:]):
        a, b = roads[ri], roads[rj]
        ea, eb = (0 if rv else -1), (-1 if rw else 0)
        sa, sb = (-1.0 if rv else 1.0), (-1.0 if rw else 1.0)     # to driving direction
        m = a.dirs()[ea] * sa + b.dirs()[eb] * sb
        m /= max(float(np.linalg.norm(m)), 1e-9)
        a.tan[ea], b.tan[eb] = m * sa, m * sb


def _taper(roads, joints):
    """Where one street changes width from one OSM piece to the next, the narrower piece widens
    gradually towards the joint (over 10-30 m) instead of a step in the kerb line."""
    count = 0
    for (ri, rv), (rj, rw) in joints:
        a, b = roads[ri], roads[rj]
        if a.bridge != b.bridge or abs(a.hw - b.hw) < 0.15:
            continue
        # The joint is at a's end 1 (a walked forwards) or end 0 (backwards); at b's end 0 or 1.
        if a.hw < b.hw:
            r, at_end, dh = a, not rv, b.hw - a.hw
        else:
            r, at_end, dh = b, rw, a.hw - b.hw
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(r.pts, axis=0), axis=1))])
        e = (s[-1] - s) if at_end else s
        length = float(np.clip(16.0 * dh, 10.0, 30.0))
        f = np.clip(1.0 - e / length, 0.0, 1.0)
        r.flare = np.maximum(r.flare, dh * f * f * (3 - 2 * f))
        count += 1
    return count


WIDEN = 0.12       # a carriageway edge moves out by at most this much per metre along the street
WIDEN_REACH = 40.0


def ease_widths(roads) -> int:
    """No jump in the edge of a carriageway along a street: where the next piece (or the next point) is wider, the
    narrower one widens towards it at WIDEN. On bridges everywhere (footway, parapet and lane sprang sideways by up
    to 2.5 m within a point or two), on the ground only where a bridge begins or ends. Returns the pieces changed."""
    changed, done = 0, set()
    for ri, r in enumerate(roads):
        if ri in done or not r.bridge or r.tunnel or r.z is None or len(r.pts) < 2:
            continue
        parts, s = _chain_view(roads, ri)
        ids = np.concatenate([np.full(len(o), rj) for rj, o in parts])
        at = np.concatenate([o for _, o in parts])
        done |= {rj for rj, _ in parts}
        hw = np.array([roads[k].hw for k in ids])
        fl = np.array([0.0 if roads[k].flare is None or len(roads[k].flare) != len(roads[k].pts) else roads[k].flare[i]
                       for k, i in zip(ids, at)])
        deck = np.array([roads[k].bridge and not roads[k].tunnel for k in ids])
        edge = hw + fl
        # (the rounded corner of a junction on the ground stays what it is: it is measured without its flare)
        src = np.where(deck, edge, hw)
        want = edge.copy()
        for i in range(len(edge)):
            near = np.flatnonzero(np.abs(s - s[i]) < WIDEN_REACH)
            near = near[deck[near] | deck[i]]
            if len(near):
                want[i] = max(want[i], float((src[near] - WIDEN * np.abs(s[near] - s[i])).max()))
        for rj in dict.fromkeys(ids.tolist()):
            m = ids == rj
            add = want[m] - edge[m]
            if roads[rj].ring or add.max() < 0.02:
                continue
            o = roads[rj]
            f = np.zeros(len(o.pts)) if o.flare is None or len(o.flare) != len(o.pts) else o.flare.copy()
            f[at[m]] = want[m] - o.hw
            o.flare = f
            changed += 1
    return changed


DECK_LAP = 1.2       # m a deck runs onto the carriageway of the deck it joins


def cut_on_decks(roads, index) -> int:
    """On bridges, too, a road ends at the edge of the more important one it joins (_pin_junctions does it on the
    ground): a link of 13 m lay across all lanes of a flyover with its own edge lines. index: with bridges.
    Returns the points left out."""
    n_cut = 0
    for ri in sorted(range(len(roads)), key=lambda k: _key(roads, k), reverse=True):
        r = roads[ri]
        if not r.bridge or r.tunnel or r.ring or r.z is None or len(r.pts) < 2:
            continue
        me = _key(roads, ri)
        if r.keep is None or len(r.keep) != len(r.pts):
            r.keep = np.ones(len(r.pts), bool)
        lo, hi = r.pts.min(axis=0) - 1, r.pts.max(axis=0) + 1
        same = {k for k, _ in r.chain} if r.chain else set()
        pairs = [(oj, si) for oj, si in index.near(lo[0], lo[1], hi[0], hi[1])
                 if oj != ri and oj not in same and roads[oj].z is not None and not roads[oj].tunnel
                 and _key(roads, oj) > me and (roads[oj].keep is None or (roads[oj].keep[si] and roads[oj].keep[si + 1]))]
        if not pairs:
            continue
        segs = _Segs(roads, pairs)
        t, dist, off = _project_many(r.pts, segs.a, segs.b)
        ohw = segs.half_width(t)
        inside = dist < ohw - DECK_LAP
        zo = np.array([[roads[oj].z[si] for oj, si in pairs], [roads[oj].z[si + 1] for oj, si in pairs]])
        zs = zo[0] * (1 - t) + zo[1] * t
        inside &= np.abs(zs - r.z[:, None]) < 1.0
        deep = inside.any(axis=1)
        if not deep.any():
            continue
        # a ramp merging alongside keeps its own lane until it lies wholly on the other carriageway
        k = np.where(inside, dist, np.inf).argmin(axis=1)
        rows = np.arange(len(r.pts))
        sd = segs.b - segs.a
        sd = sd / np.maximum(np.linalg.norm(sd, axis=1, keepdims=True), 1e-9)
        par = np.abs((r.dirs() * sd[k]).sum(axis=1))
        whole = dist[rows, k] + r.hw < ohw[rows, k] + 0.3
        deep &= whole | (par < 0.94)
        r.keep &= ~deep
        n_cut += int(deep.sum())
    return n_cut


LINK_NEAR = 25.0   # m along a street: its pieces closer than this never pin each other
TOUCH = 0.4    # carriageways closer than this (m, edge to edge) are one surface: same height there


def _touch_pin(roads, index, only=None):
    """Forks and roads running side by side: where a road's carriageway overlaps or touches a more
    important one's without its centre being on it (two roads leaving a junction at a shallow angle,
    a driveway along a street), its near edge is brought to the other road's edge height and eased in
    along the road. Otherwise their surfaces meet with a ledge of the height difference."""
    order = sorted(range(len(roads)) if only is None else only, key=lambda k: _key(roads, k), reverse=True)
    changed = 0
    for ri in order:
        r = roads[ri]
        if r.bridge or r.ring or r.z is None or len(r.pts) < 3:
            continue
        me = _key(roads, ri)
        n = len(r.pts)
        target = np.full(n, np.nan)
        gap_best = np.full(n, np.inf)
        lo, hi = r.pts.min(axis=0), r.pts.max(axis=0)
        reach = r.hw + 6.0
        cam = 0.0 if r.oneway else CAMBER
        for oj, si in index.near(lo[0] - reach, lo[1] - reach, hi[0] + reach, hi[1] + reach):
            o = roads[oj]
            if oj == ri or oj in r.linked or o.z is None or o.tunnel or _key(roads, oj) < me                     or not (o.keep[si] and o.keep[si + 1]):
                continue
            t, dist, off = _project(r.pts, o.pts[si], o.pts[si + 1])
            ohw = o.hw + o.flare[si] * (1 - t) + o.flare[si + 1] * t
            gap = dist - ohw - r.hw
            on = (gap < TOUCH) & (dist >= ohw - 0.02) & (gap < gap_best)    # (centre on it: _overlap_pin)
            if not on.any():
                continue
            # the other road's edge height on our side, and our centre above our edge by the camber
            edge = o.surface_z(si, t[on], np.sign(off[on]) * ohw[on]) + cam * r.hw
            ok = np.abs(edge - r.z[on]) < WARP_MAX
            idx = np.flatnonzero(on)[ok]
            target[idx] = edge[ok]
            gap_best[idx] = gap[on][ok]
        anchors = ~np.isnan(target) & ~(r.pinned if r.pinned is not None else np.zeros(n, bool))
        if not anchors.any():
            continue
        need = np.where(anchors, target - r.z, 0.0)
        if np.abs(need).max() < 0.02:
            continue
        _blend_in(roads, ri, anchors, need)
        r.pinned = anchors if r.pinned is None else (r.pinned | anchors)
        changed += 1
    return changed


def _owners(roads, index, ri, pts):
    """Index of the road whose carriageway covers each point and that ri gives way to (the same
    choice as owner_surface), -1 where none does."""
    own = np.full(len(pts), -1)
    segs = _owner_segs(roads, index, ri, pts) if len(pts) else None
    if segs is None:
        return own
    roads_of = np.array([oj for oj, _ in segs.pairs])
    for c0, c1 in segs.chunks(pts):
        t, dist, _ = _project_many(pts[c0:c1], segs.a, segs.b)
        rows, col, _ = _owner_pick(segs, t, dist, -0.02)
        own[c0 + rows] = roads_of[col]
    return own


def _surface_near(o, index, oj, p):
    """Surface height of road o at point p (its edge height carried on beyond the edge)."""
    sis = [si for rj, si in index.near(p[0] - 1, p[1] - 1, p[0] + 1, p[1] + 1) if rj == oj]
    if not sis:
        return None
    sis = np.asarray(sis)
    t, dist, off = _project_many(np.asarray(p, float)[None, :], o.pts[sis], o.pts[sis + 1])
    k = int(np.argmin(dist[0]))     # the first of equal distances, as the loop kept it
    if not np.isfinite(dist[0, k]):
        return None
    return float(o.surface_z(int(sis[k]), t[0, k], off[0, k]))


def _tilts(roads, index, only=None):
    """Over the last metres before a junction a road takes over the cross slope of the road it
    runs into (e.g. that road's gradient across the side road) and its own camber fades out, so
    both of its edges meet the other surface at the same height. Worked out along the whole street,
    so the fade runs on into the next OSM piece instead of ending in a twist at the joint."""
    count = 0
    for ri in (range(len(roads)) if only is None else only):
        roads[ri].tilt, roads[ri].crown = None, None
    done = set()
    order = sorted(range(len(roads)) if only is None else only, key=lambda k: _key(roads, k), reverse=True)
    for ri in order:
        if ri in done or roads[ri].z is None or len(roads[ri].pts) < 2:
            continue
        parts, s = _chain_view(roads, ri)
        done.update(rj for rj, _ in parts)
        rev = {rj: bool(len(o) > 1 and o[0] > o[-1]) for rj, o in parts}
        pts = np.concatenate([roads[rj].pts[o] for rj, o in parts])
        d = np.concatenate([roads[rj].dirs()[o] * (-1.0 if rev[rj] else 1.0) for rj, o in parts])
        own = np.concatenate([
            np.full(len(o), -1) if (roads[rj].bridge or roads[rj].ring or len(roads[rj].pts) < 3)
            else _owners(roads, index, rj, roads[rj].pts)[o] for rj, o in parts])
        anchors = np.flatnonzero(own >= 0)
        if not len(anchors):
            continue
        hw = max(roads[rj].hw for rj, _ in parts)
        fade = float(np.clip(2 * hw + 6.0, 8.0, 16.0))
        k = np.clip(np.searchsorted(s[anchors], s), 0, len(anchors) - 1)
        prev, nxt = anchors[np.clip(k - 1, 0, len(anchors) - 1)], anchors[k]
        a = np.where(np.abs(s - s[prev]) < np.abs(s - s[nxt]), prev, nxt)
        w = np.clip(1.0 - np.abs(s - s[a]) / fade, 0.0, 1.0)
        w = w * w * (3 - 2 * w)
        left = np.column_stack([-d[:, 1], d[:, 0]])
        tilt = np.zeros(len(pts))
        for i in np.flatnonzero(w > 0):
            oj = int(own[a[i]])
            o = roads[oj]
            zl = _surface_near(o, index, oj, pts[i] + left[i])
            zr = _surface_near(o, index, oj, pts[i] - left[i])
            if zl is None or zr is None:
                w[i] = 0.0
                continue
            tilt[i] = np.clip((zl - zr) / 2.0, -0.12, 0.12) * w[i]
        if not (w > 0).any():
            continue
        at = 0
        for rj, o in parts:
            rr = roads[rj]
            sl = slice(at, at + len(o))
            at += len(o)
            if rr.bridge or rr.ring or not (w[sl] > 0).any():
                continue
            rr.tilt = np.zeros(len(rr.pts))
            rr.crown = np.ones(len(rr.pts))
            rr.tilt[o] = tilt[sl] * (-1.0 if rev[rj] else 1.0)    # (left of the piece's own direction)
            rr.crown[o] = 1.0 - w[sl]
            count += 1
    return count


MOUTH_MIN, MOUTH_MAX = 4.0, 30.0   # length of the vertical curve where a road leaves another one (m)


def _mouths(roads, index, only=None):
    """Where a road leaves the surface of a more important one (a side road at a junction), its own
    gradient starts at once: on a slope a flat junction followed by 15 % made a sharp kink right at
    the other road's edge, felt as a step. The first metres become a vertical curve (cubic Hermite)
    from the other road's slope at the last point on it to the road's own height and gradient
    further on; the longer, the bigger the change of gradient."""
    count = 0
    for ri in (range(len(roads)) if only is None else only):
        r = roads[ri]
        if r.bridge or r.ring or r.z is None or r.pinned is None or len(r.pts) < 4 or not r.pinned.any():
            continue
        pin = r.pinned
        n = len(r.pts)
        z0 = r.z.copy()
        for p in range(n):
            if not pin[p]:
                continue
            for sgn in (1, -1):
                j = p + sgn
                if not 0 <= j < n or pin[j]:
                    continue
                # slope of the surface the road leaves, along the road (from the point before p)
                b = p - sgn
                if 0 <= b < n and pin[b]:
                    g0 = (z0[p] - z0[b]) * sgn / STEP
                else:
                    zb = owner_surface(roads, index, ri, (r.pts[p] - sgn * r.dirs()[p] * STEP)[None, :], dip=False)[0]
                    g0 = 0.0 if np.isnan(zb) else (z0[p] - zb - 0.01) / STEP
                # own gradient a little further on, and how far the curve has to run
                far = int(np.clip(p + sgn * int(MOUTH_MAX / STEP), 0, n - 1))
                stop = j
                while stop != far and not pin[stop + sgn] and 0 <= stop + sgn < n:
                    stop += sgn
                avail = abs(stop - p)
                if avail < 2:
                    continue
                g_own = (z0[min(n - 1, max(0, stop))] - z0[min(n - 1, max(0, stop - sgn))]) * sgn / STEP
                if abs(g_own - g0) < 0.03:
                    continue          # no real change of gradient: leave the profile alone
                length = float(np.clip(abs(g_own - g0) * 150.0, MOUTH_MIN, MOUTH_MAX))   # curvature <= ~0.02/m
                k = min(avail // 2 if pin[min(n - 1, max(0, stop))] else avail, int(round(length / STEP)))
                if k < 2:
                    continue
                q = p + sgn * k
                g1 = (z0[q] - z0[q - sgn]) * sgn / STEP
                L = k * STEP
                u = np.arange(1, k) / k
                h00, h10 = 2 * u**3 - 3 * u**2 + 1, u**3 - 2 * u**2 + u
                h01, h11 = -2 * u**3 + 3 * u**2, u**3 - u**2
                zz = h00 * z0[p] + h10 * L * g0 + h01 * z0[q] + h11 * L * g1
                idx = p + sgn * np.arange(1, k)
                r.z[idx] = zz
                count += 1
    return count


def _chain_view(roads, ri):
    """The street road ri belongs to as one line: [(road, point order)] in driving order and the
    distance along the street of every point (pieces share their joint point)."""
    r = roads[ri]
    seq = r.chain if r.chain and any(k == ri for k, _ in r.chain) else [(ri, False)]
    parts, s_all, s0 = [], [], 0.0
    for rj, rev in seq:
        o = roads[rj]
        order = np.arange(len(o.pts))[::-1] if rev else np.arange(len(o.pts))
        seg = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(o.pts[order], axis=0), axis=1))])
        parts.append((rj, order))
        s_all.append(s0 + seg)
        s0 += seg[-1]
    return parts, np.concatenate(s_all)


def _blend_in(roads, ri, anchors, delta, fade=15.0):
    """Shift road ri's heights by delta at the anchor points and ease the shift out along the
    street (vertical curve: longer on faster roads). The easing runs on into the street's other
    OSM pieces (their pinned points stay where they are): a correction that stopped at the end of
    a short piece left a step to the next one. Between two anchors both corrections are blended."""
    r = roads[ri]
    parts, s = _chain_view(roads, ri)
    z = np.concatenate([roads[rj].z[o] for rj, o in parts])
    # points already laid onto other roads (this road's and its neighbours') stay where they are
    fixed = [roads[rj].pinned[o] if roads[rj].pinned is not None and len(roads[rj].pinned) == len(o)
             else np.zeros(len(o), bool) for rj, o in parts]
    anc = np.concatenate([(anchors[o] | f) if rj == ri else f for (rj, o), f in zip(parts, fixed)])
    dl = np.concatenate([delta[o] if rj == ri else np.zeros(len(o)) for rj, o in parts])
    pi = np.flatnonzero(anc)
    if not len(pi):
        return
    k = np.searchsorted(pi, np.arange(len(s)))
    prev, nxt = pi[np.clip(k - 1, 0, len(pi) - 1)], pi[np.clip(k, 0, len(pi) - 1)]
    smooth = lambda f: f * f * (3 - 2 * f)  # noqa: E731
    prio = min(10, max(1, r.priority + (2 if r.on_route else 0)))
    fl = max(fade, 0.35 * PROFILE_WAVE[prio])
    fa = np.where(k > 0, smooth(np.clip(1.0 - np.abs(s - s[prev]) / fl, 0.0, 1.0)), 0.0)
    fb = np.where(k < len(pi), smooth(np.clip(1.0 - np.abs(s[nxt] - s) / fl, 0.0, 1.0)), 0.0)
    out = z + (fa * dl[prev] + fb * dl[nxt]) / np.maximum(1.0, fa + fb)
    out[anc] = z[anc] + dl[anc]
    at = 0
    for rj, o in parts:
        # (bridge pieces of the street too: skipping them until their own turn left 1 m steps
        # where a road was corrected next to its bridge)
        if roads[rj].z is not None:
            roads[rj].z[o] = out[at:at + len(o)]
        at += len(o)


BREAK = {False: (0.03, 0.012), True: (0.06, 0.03)}   # grade change per metre: found above / eased to (True: minor)
EASE_SPANS = (1, 2, 3, 5, 8, 12, 18, 27, 40)    # metres a ramp may reach on either side of a break
EASE_MOVE = 0.6    # ... and the most it may move a road


def ease_breaks(roads, only=None, index=None):
    """Round every sudden change of grade along a street. The passes before lay stretches of a road onto
    different neighbours one after the other and hold them there: where the neighbour changes, two held heights
    stood side by side (0.67 m within one metre beside the Hardbruecke, 0.4 m on its deck). Around each break the
    street follows a cubic curve between the good heights before and after it, chosen to change the grade gently and
    to leave alone the points that lie on other carriageways (index: SegmentIndex with bridges). Runs over the whole chain of OSM pieces, so a step at a joint goes too. Returns breaks eased."""
    done, n = set(), 0
    for ri in (range(len(roads)) if only is None else only):
        r = roads[ri]
        if ri in done or r.z is None or r.ring or len(r.pts) < 2:
            continue
        parts, s_all = _chain_view(roads, ri)
        done |= {k for k, _ in parts}
        if any(roads[k].z is None or roads[k].ring for k, _ in parts):
            continue
        z_all = np.concatenate([roads[k].z[o] for k, o in parts])
        s, first, inv = np.unique(np.round(s_all, 4), return_index=True, return_inverse=True)
        if len(s) < 6:
            continue
        z = np.bincount(inv, z_all) / np.bincount(inv)       # (a joint's two heights: their mean)
        old = z.copy()
        step = np.zeros(len(s), bool)
        step[inv[np.flatnonzero(np.abs(z_all - z[inv]) > 0.01)]] = True
        prio = max(roads[k].priority + (2 if roads[k].on_route else 0) for k, _ in parts)
        find, want = BREAK[prio <= 3]
        held = np.zeros(len(s))
        if index is not None:
            on = np.concatenate([np.abs(owner_surface(roads, index, k, roads[k].pts[o], dip=False) - roads[k].z[o]) < 0.15
                                 for k, o in parts])        # (NaN: on no other road)
            np.maximum.at(held, inv, on.astype(float))
        side = np.concatenate([roads[k].beside[o] if getattr(roads[k], "beside", None) is not None and len(roads[k].beside) == len(o)
                               else np.zeros(len(o), bool) for k, o in parts])     # (level with the lane beside)
        np.maximum.at(held, inv, side.astype(float))
        held[[0, -1]] = 1.0
        stuck = np.zeros(len(s) - 2, bool)
        for _ in range(80):
            g = np.diff(z) / np.diff(s)
            dg = np.abs(np.diff(g))
            dg[stuck] = 0.0
            i = int(dg.argmax()) + 1
            if dg[i - 1] <= find:
                break
            best = None
            for wa in EASE_SPANS:
                a = max(0, i - wa)
                for wb in EASE_SPANS:
                    b = min(len(s) - 1, i + wb)
                    L = s[b] - s[a]
                    ga = (z[a] - z[a - 3]) / (s[a] - s[a - 3]) if a >= 3 else (z[b] - z[a]) / L
                    gb = (z[b + 3] - z[b]) / (s[b + 3] - s[b]) if b + 3 < len(s) else (z[b] - z[a]) / L
                    u = (s[a:b + 1] - s[a]) / L
                    c = ((2 * u**3 - 3 * u**2 + 1) * z[a] + (u**3 - 2 * u**2 + u) * L * ga
                         + (-2 * u**3 + 3 * u**2) * z[b] + (u**3 - u**2) * L * gb)
                    move = np.abs(c - old[a:b + 1])
                    if move.max() > EASE_MOVE:
                        continue
                    lo, hi = max(0, a - 1), min(len(s), b + 2)
                    t = z[lo:hi].copy()
                    t[a - lo:b + 1 - lo] = c
                    worst = float(np.abs(np.diff(np.diff(t) / np.diff(s[lo:hi]))).max())
                    cost = max(worst, want) + 0.05 * float(move.max()) + 0.4 * float((move * held[a:b + 1]).max())
                    if best is None or cost < best[0]:
                        best = (cost, worst, a, b, c)
            if best is None or best[1] >= dg[i - 1] - 1e-4:
                stuck[i - 1] = True
                continue
            z[best[2]:best[3] + 1] = best[4]
            n += 1
        if np.abs(z - old).max() > 1e-6 or step.any():
            back = z[inv]
            at = 0
            for k, o in parts:
                roads[k].z[o] = back[at:at + len(o)]
                at += len(o)
    return n


WARP_MAX = 1.0    # a road point is laid onto another road's surface only if it is this close to it
DIP = 0.07        # ... and deeper under it away from its edge, so it never flickers through
DIP_FROM = 1.2    # (from this far inside the edge: a dip right at the edge left a groove along it)
GUARD = 1.0       # nothing of a lesser road rises above a more important one's surface within its
                  # carriageway and this far beyond its edge (the outer edge lines are the border).
                  # (1 m flattened side roads that climb away from the junction into a shelf + step)


def _key(roads, k):
    """Junction order: the more important road owns the overlap (equal rank: the earlier one)."""
    return roads[k].rank, -k


def owner_surface(roads, index, ri, pts, margin=-0.02, beyond=None, dip=True, skip=None):
    """Surface height (just under it: 1 cm at its edge, DIP more from 0.2 m inside) of the most
    important road above ri in junction order whose carriageway, with its rounded corners, covers
    each point; NaN where none does. skip (n, 2): roads that do not count at a point (parted by a wall)."""
    out = np.full(len(pts), np.nan)
    if not len(pts):
        return out
    segs = _owner_segs(roads, index, ri, pts)
    if segs is None:
        return out
    for c0, c1 in segs.chunks(pts):
        t, dist, oo = _project_many(pts[c0:c1], segs.a, segs.b)
        if skip is not None:
            of = np.array([oj for oj, _ in segs.pairs])
            dist = np.where((of[None, :] == skip[c0:c1, :1]) | (of[None, :] == skip[c0:c1, 1:]), np.inf, dist)
        # the most important road, and of its segments the nearest: a segment whose end merely
        # reaches the point (t clamped) would give the height a few metres along the road
        rows, col, ohw = _owner_pick(segs, t, dist, margin)
        for k in np.unique(col):
            rr = rows[col == k]
            oj, si = segs.pairs[k]
            inside = ohw[rr, k] - dist[rr, k]
            under = 0.01 + ((0.01 * np.clip(inside / 0.3, 0.0, 1.0) + DIP * np.clip((inside - DIP_FROM) / 1.0, 0.0, 1.0))
                            if dip else 0.0)
            out[c0 + rr] = roads[oj].surface_z(si, t[rr, k], oo[rr, k]) - under
            if beyond is not None:
                beyond[c0 + rr] = np.maximum(0.0, dist[rr, k] - ohw[rr, k])
    return out


def _owner_segs(roads, index, ri, pts):
    """Segments of the roads ri gives way to near pts (the candidates of owner_surface/_owners)."""
    r = roads[ri]
    me = _key(roads, ri)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    pairs = []
    for oj, si in index.near(lo[0] - 1, lo[1] - 1, hi[0] + 1, hi[1] + 1):
        o = roads[oj]
        if oj == ri or oj in r.linked or o.z is None or _key(roads, oj) < me or not (o.keep[si] or o.keep[si + 1]):
            continue
        pairs.append((oj, si))
    return _Segs(roads, pairs) if pairs else None


def _parted(r, sel, k):
    """(len(sel) * k, 2): the roads a wall parts from road r at each cross sample (level_cuts), -1: none.
    r is not laid onto those there: the two surfaces end at the wall, each at its own height."""
    if r.cut is None or r.cut_other is None or len(r.cut) != len(r.pts):
        return None
    o = np.where(np.isfinite(r.cut[sel]), r.cut_other[sel], -1)
    return np.repeat(o, k, axis=0) if (o >= 0).any() else None


def _at_wall(r, sel, off):
    """(m, k) bool: cross samples on a side of road r that ends at a wall (level_cuts). There the carriageway
    keeps its own height right up to the wall: it folded up or down 40 cm just before it wherever a third street
    (not the one noted for the wall) lay within reach (Basel: three streets meeting beside a ramp)."""
    if r.cut is None or len(r.cut) != len(r.pts):
        return np.zeros(np.shape(off), bool)
    on = np.isfinite(r.cut[sel])
    return np.where(np.asarray(off) < 0, on[:, :1], on[:, 1:])


def section(roads, index, ri, sel, unit, off=None):
    """Road surface points of road ri at points sel and cross offsets unit * (half width + flare)
    (or the offsets `off` (m, k) themselves): (xy (m, k, 2), z (m, k)). Where the carriageway lies on
    a more important road (junctions, rounded corners, driveways) each point is laid just under that
    road's surface, so the two surfaces meet without a step and nothing of this road shows on top of
    the other."""
    r = roads[ri]
    left = np.column_stack([-r.dirs()[sel, 1], r.dirs()[sel, 0]])
    hwp = r.hw + (r.flare[sel] if r.flare is not None else 0.0) * np.ones(len(sel))
    if off is None:
        off = unit[None, :] * hwp[:, None]
    xy = r.pts[sel, None, :] + left[:, None, :] * off[..., None]
    z = r.cross_z(sel, off)
    skip = _parted(r, sel, off.shape[1])
    reach = np.where(_at_wall(r, sel, off), LOW_WALL, WARP_MAX)
    if index is not None and r.bridge and not r.tunnel and hasattr(index, "with_bridges"):
        # a deck is laid onto a more important deck it overlaps at about its level (a merging ramp,
        # one-way decks side by side: two coplanar surfaces flickered) and onto the street at its ends
        bi = index.with_bridges()
        zo = owner_surface(roads, bi, ri, xy.reshape(-1, 2), skip=skip).reshape(z.shape)
        lay = ~np.isnan(zo) & (np.abs(zo - z) < reach)
        z = np.where(lay, zo, z)
    elif index is not None and not r.bridge:
        zo = owner_surface(roads, index, ri, xy.reshape(-1, 2), skip=skip).reshape(z.shape)
        lay = ~np.isnan(zo) & (np.abs(zo - z) < reach)
        z = np.where(lay, zo, z)
        z = _capped(roads, index, ri, xy.reshape(-1, 2), z.reshape(-1), skip, reach.reshape(-1)).reshape(z.shape)
    return xy, z


def _capped(roads, index, ri, pts, z, skip=None, reach=None):
    """z, but never above the surface of a more important road whose carriageway (plus GUARD)
    covers the point: a lesser road (a gravel track beside a main road, the skirt of a side road,
    a point too far off to be laid) can never lie on top of it."""
    out = np.zeros(len(pts))
    cap = owner_surface(roads, index, ri, pts, margin=GUARD, beyond=out, skip=skip)
    over = ~np.isnan(cap) & (z > cap) & (z - cap < (WARP_MAX if reach is None else reach))    # (not a road passing over it)
    return np.where(over, cap, z)


def _overlap_pin(roads, index, tol=0.03, max_dz=WARP_MAX, only=None):
    """Wherever the centre of a road lies on a more important road, bring it to that surface and
    ease it in along the road. The centreline pinning above only catches roads whose end runs into
    the other road at a clean junction; this also catches side roads meeting at a shallow angle,
    driveways and pieces of equal rank. The cross-section is laid onto the other surface point by
    point when the ribbon is built (see section). Returns the number of roads changed."""
    order = sorted(range(len(roads)) if only is None else only, key=lambda k: _key(roads, k), reverse=True)
    changed = 0
    for ri in order:
        r = roads[ri]
        if r.bridge or r.z is None or len(r.pts) < 2:
            continue
        # (the profile goes to the surface itself; only the mesh points hidden under the other
        # road dip deeper. With the dip the eased-out correction pulled the visible road down too.)
        need = owner_surface(roads, index, ri, r.pts, dip=False) - r.z
        need[np.abs(need) > max_dz] = np.nan
        anchors = ~np.isnan(need)
        if not anchors.any() or np.nanmax(np.abs(need)) < tol:
            continue
        _blend_in(roads, ri, anchors, np.nan_to_num(need))
        r.pinned = anchors if r.pinned is None else (r.pinned | anchors)
        changed += 1
    return changed


def _owner_at(roads, index, ri, pts):
    """For each point of road ri: (owner road index or -1, segment, t, offset, continuation) of a
    more important road whose carriageway contains the point. Continuation points sit at the owner's
    end where r carries on in the same direction: they take the owner's height but keep their mesh."""
    r = roads[ri]
    n = len(pts)
    owner = np.full(n, -1)
    seg = np.zeros(n, int)
    tt = np.zeros(n)
    oo = np.zeros(n)
    best = np.full(n, -np.inf)
    nearest = np.full(n, np.inf)
    cont = np.zeros(n, bool)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    near_end = (s < 15) | (s > s[-1] - 15)
    tang = np.gradient(pts, axis=0)
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
    for oj, si in index.near(lo[0], lo[1], hi[0], hi[1]):
        o = roads[oj]
        if oj == ri or o.rank < r.rank or oj in r.linked:
            continue            # linked pieces share one smoothed profile: nothing to pin
        t, dist, off = _project(pts, o.pts[si], o.pts[si + 1])
        inside = dist < o.hw - 0.2
        # Ignore everything beyond the owner's ends (continuations, not junctions). Testing only the
        # end segments is not enough: a point just past the start also lies within reach of segment 1.
        d0 = o.pts[1] - o.pts[0]
        d1 = o.pts[-1] - o.pts[-2]
        # Only for continuations (roughly the same direction); a side road that meets the owner at
        # one of its split points must still be pinned to it.
        margin = 2.0 * STEP   # shared end points and the next sample stay with the road that ends
        u0, u1 = d0 / max(np.linalg.norm(d0), 1e-9), d1 / max(np.linalg.norm(d1), 1e-9)
        a0, a1 = (pts - o.pts[0]) @ u0, (pts - o.pts[-1]) @ u1
        along0, along1 = np.abs(tang @ u0) > 0.8, np.abs(tang @ u1) > 0.8
        beyond = (a0 <= margin) & along0 | (a1 >= -margin) & along1
        if np.linalg.norm(o.pts[0] - o.pts[-1]) < 0.5:
            beyond[:] = False   # a closed loop (roundabout) has no ends: the half plane behind its
            #                     start point unpinned a whole entry (1.5 m step, Glarus)
        # Points around the shared end are pinned for the height match only (no cut, no gap).
        own_end = (s <= margin) | (s >= s[-1] - margin)   # only where r itself ends
        joint = own_end & ((np.linalg.norm(pts - o.pts[0], axis=1) <= 0.5 * STEP) & along0 & (si == 0)
                           | (np.linalg.norm(pts - o.pts[-1], axis=1) <= 0.5 * STEP) & along1
                           & (si == len(o.pts) - 2))
        inside = inside & ~beyond | joint
        if o.rank == r.rank:
            if oj > ri:
                continue        # equal rank: only the later road gives way (owners are pinned first)
            inside &= near_end  # (the road that ends here)
        better = inside & ((o.rank > best) | ((o.rank == best) & (dist < nearest)))   # nearest segment
        owner[better], seg[better], tt[better], oo[better], best[better] = oj, si, t[better], off[better], o.rank
        nearest[better] = dist[better]
        cont[better] = joint[better]
    return owner, seg, tt, oo, cont


def _pin_junctions(roads, index, fade=15.0):
    order = sorted(range(len(roads)), key=lambda k: -roads[k].rank)
    for ri in order:
        r = roads[ri]
        r.keep = np.ones(len(r.pts), bool)
        r.pinned = np.zeros(len(r.pts), bool)
        if r.bridge:
            continue
        owner, seg, t, off, cont = _owner_at(roads, index, ri, r.pts)
        # An owner that is not built at that place (cut there by a still more important road) owns
        # nothing: no pin to its height and no cut. It left a hole nobody covered (Glarus start: the
        # route's side road owned the end of the main road, but was itself cut by the main road's
        # other piece), and pinning there made a 9 cm step between the two pieces of the main road.
        built = np.array([o >= 0 and bool(roads[o].keep[s]) and bool(roads[o].keep[min(s + 1, len(roads[o].keep) - 1)])
                          for o, s in zip(owner, seg)])
        owner = np.where(built, owner, -1)
        pinned = owner >= 0
        r.pinned = pinned
        r.pin_at = [(int(o), int(sg), float(tt), float(oo)) if o >= 0 else None
                    for o, sg, tt, oo in zip(owner, seg, t, off)]
        if not pinned.any():
            continue
        target = np.array([roads[o].surface_z(s, tt, oo) if o >= 0 else 0.0
                           for o, s, tt, oo in zip(owner, seg, t, off)])
        # tuck just under the owner's surface; eased out along the whole street (vertical curve)
        _blend_in(roads, ri, pinned, np.where(pinned, target - 0.01 - r.z, 0.0), fade)
        # Do not build road mesh deep inside the owner, keep ~1 m overlap under its surface.
        deep = pinned & ~cont & (np.array([abs(oo) for oo in off]) < np.array(
            [roads[o].hw - 1.2 if o >= 0 else 0 for o in owner]))
        r.keep = ~deep


def _bridges(roads, index, dem):
    """Bridge decks run straight between the heights of the roads they connect to."""
    loose = []
    for r in roads:
        if not r.bridge or r.z is not None:
            continue
        ends, found = [], 0
        for p in (r.pts[0], r.pts[-1]):
            z = None
            for oj, si in index.near(p[0] - 2, p[1] - 2, p[0] + 2, p[1] + 2):
                o = roads[oj]
                t, dist, off = _project(p[None, :], o.pts[si], o.pts[si + 1])
                if dist[0] < o.hw + 1:
                    z = float(o.surface_z(si, t[0], 0.0))
                    break
            found += z is not None
            ends.append(z if z is not None else float(np.nan_to_num(dem.sample(p[0:1], p[1:2])[0])))
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(r.pts, axis=0), axis=1))])
        f = s / max(s[-1], 1e-6)
        r.z = ends[0] + f * (ends[1] - ends[0])
        # A lone bridge that leads nowhere (its continuation is private or outside the region) stood
        # 2 m over the river bank and ended in the air (Glarus): it is not built.
        r.keep = np.full(len(r.pts), found == 2 or r.on_route or (found == 1 and s[-1] > 30.0))
        if not r.keep.all():
            loose.append(r)
    # ... unless it goes on in another bridge or tunnel piece that is built: the second tube of a road
    # tunnel (one-way ways between other tunnel ways) had no carriageway, traffic drove in the void (Bern)
    while True:
        back = [r for r in loose if any(o is not r and o.bridge and o.z is not None and o.keep is not None and o.keep.all()
                                        and np.hypot(*(o.pts[[0, -1]] - p).T).min() < 1.5
                                        for o in roads for p in (r.pts[0], r.pts[-1]))]
        if not back:
            return
        for r in back:
            r.keep = np.ones(len(r.pts), bool)
        loose = [r for r in loose if not any(r is b for b in back)]


FIN = 2.0    # a rounded corner may end this much further from the other road's edge than the plain one


def _mouth_radius(roads, r, at, oi, rad, index=None):
    """Largest corner radius (<= rad) whose widened mouth still ends at the road it joins. Where that road
    ends beside the mouth or runs off at a sharp angle there is nothing to round into: the quarter circle stood
    out into the grass as a pointed fin (51 of 1098 mouths in Zuerich)."""
    d = r.dirs()[at]
    left = np.array([-d[1], d[0]])
    ks = {oi} | {k for k, _ in (roads[oi].chain or ())}
    if index is not None:       # any other road at the mouth will do (one may end where the next goes on)
        w = r.hw + rad + 1.0
        x, y = r.pts[at]
        ks |= {k for k, _ in index.near(x - w, y - w, x + w, y + w)
               if roads[k] is not r and k not in r.linked and not roads[k].bridge}

    def gaps(w):
        q = np.array([r.pts[at] + left * w, r.pts[at] - left * w])
        return np.min([_project_many(q, roads[k].pts[:-1], roads[k].pts[1:])[1].min(axis=1) - roads[k].hw
                       for k in ks if len(roads[k].pts) > 1], axis=0)

    plain = np.maximum(gaps(r.hw), 0.0)
    for f in (1.0, 0.8, 0.6, 0.4, 0.2):
        if (gaps(r.hw + f * rad) - plain <= FIN).all():
            return f * rad
    return 0.0


def _flares(roads, index=None):
    """Round the corners where a road meets a more important one: over the last few metres before
    the junction the carriageway widens along a quarter circle (kerb radius), like a real
    junction, instead of butting square against the other road.

    The widening is the same on both sides, so at an acute junction one side would reach far onto
    the other road (a dark wedge on its carriageway); it is cut back wherever an edge point would
    lie on another road."""
    for r in roads:
        r.flare = np.zeros(len(r.pts))
        if r.bridge or r.ring or r.keep is None or r.keep.all():
            continue
        rad0 = float(np.clip(0.8 * r.hw + 3.0, 3.5, 6.0))
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(r.pts, axis=0), axis=1))])
        for run in _runs(r.keep):
            for at, inside in ((run.start, run.start > 0), (run.stop - 1, run.stop < len(r.pts))):
                if not inside:
                    continue
                # Into a roundabout the kerb radius is small (the ring itself turns the traffic):
                # the wide junction rounding made big wings at the entries.
                cut = at - 1 if at == run.start else at + 1
                own = r.pin_at[cut] if r.pin_at is not None and 0 <= cut < len(r.pin_at) else None
                rad = float(np.clip(0.5 * r.hw + 1.5, 2.5, 4.0)) if own and roads[own[0]].ring else rad0
                if own:
                    rad = _mouth_radius(roads, r, at, own[0], rad, index)
                e = np.abs(s - s[at])
                e[: run.start] = np.inf
                e[run.stop:] = np.inf
                f = np.where(e < rad, rad - np.sqrt(np.maximum(0.0, rad * rad - (rad - e) ** 2)), 0.0) \
                    if rad > 0 else np.zeros(len(e))
                r.flare = np.maximum(r.flare, f)
    if index is not None:
        for ri, r in enumerate(roads):
            idx = np.flatnonzero(r.flare > 0.05)
            if len(idx):
                r.flare[idx] = _flare_room(roads, index, ri, idx)


ISLAND_LANE = 3.0      # free width kept on each side of a traffic island in a single carriageway
ISLAND_TAPER = 20.0    # the widening runs in and out over this (m)
ISLAND_W = (1.2, 2.5)  # width of the island built in the road (m)
ISLAND_LINES = 12.0    # the boundary lines split from the centre over this before the island (m)


def isle_axis(r, isle, step=0.5):
    """Points along a traffic island in road r from ISLAND_LINES before its nose to ISLAND_LINES
    after its tail: (s, xy, left normal, island half width (0 outside it), half width of the boundary
    lines around it). The island stands on the road's centre line, aligned with the road."""
    a, b, w = isle[0], isle[1], isle[2]
    s_ = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(r.pts, axis=0), axis=1))]
    lo, hi = max(a - ISLAND_LINES, 0.0), min(b + ISLAND_LINES, s_[-1])
    s = np.arange(lo, hi + 1e-6, step)
    xy = np.column_stack([np.interp(s, s_, r.pts[:, 0]), np.interp(s, s_, r.pts[:, 1])])
    d = np.column_stack([np.interp(s, s_, r.dirs()[:, 0]), np.interp(s, s_, r.dirs()[:, 1])])
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    left = np.column_stack([-d[:, 1], d[:, 0]])
    half = w / 2
    e = np.minimum(s - a, b - s)                   # metres inside the island (negative outside)
    nose = np.sqrt(np.clip(e / max(half * 2.5, 0.5), 0.0, 1.0))   # rounded nose and tail
    hi_ = np.where(e > 0, half * nose, 0.0)
    out = np.clip((ISLAND_LINES + e) / ISLAND_LINES, 0.0, 1.0)    # lines split before the nose
    lines = (half + 0.25) * np.where(e > 0, 1.0, out)
    return s, xy, left, hi_, lines


def island_room(roads, polys, ring_islands=()):
    """Traffic islands (AV Verkehrsinsel) that stand in a road drawn as ONE OSM way: in reality the
    carriageway widens around them, in the model the island stood in the lane and blocked one
    direction. Where less than ISLAND_LANE stays free beside an island, the road gets wider there
    on both sides (Road.island, added to the flare) with a taper; the island stays where it is.
    Returns the number of islands given room."""
    from .trees import points_in_polygon  # noqa: F401  (import cycle guard; trees imports roads)
    count = 0
    for ri, r in enumerate(roads):
        if r.island is not None and len(r.island) != len(r.pts):
            r.island = None
        r.isles = []
    for outer, holes in polys:
        ring = np.asarray(outer, float)
        if len(ring) < 3:
            continue
        if np.allclose(ring[0], ring[-1]):
            ring = ring[:-1]
        area = 0.5 * abs(np.dot(ring[:, 0], np.roll(ring[:, 1], -1)) - np.dot(ring[:, 1], np.roll(ring[:, 0], -1)))
        if area < 2.0 or area > 2500:
            continue
        c = ring.mean(axis=0)
        if any(np.linalg.norm(c - ic) < rin + 2.0 for ic, rin, _ in ring_islands):
            continue
        best = None
        for ri, r in enumerate(roads):
            if r.z is None or r.ring or r.oneway or r.bridge or len(r.pts) < 4:
                continue
            lo, hi = r.pts.min(axis=0) - r.hw - 5, r.pts.max(axis=0) + r.hw + 5
            if not (lo[0] <= c[0] <= hi[0] and lo[1] <= c[1] <= hi[1]):
                continue
            d = np.linalg.norm(r.pts - c, axis=1)
            i = int(d.argmin())
            if d[i] < r.hw + 2.0 and (best is None or d[i] < best[1]):
                best = (ri, d[i], i)
        if best is None:
            continue
        ri, _, i0 = best
        r = roads[ri]
        # island outline in the road's frame: along (index) and across (signed offset, left +)
        near = np.clip(i0 + np.arange(-60, 61), 0, len(r.pts) - 1)
        along, across = [], []
        for q in ring:
            k = near[int(np.linalg.norm(r.pts[near] - q, axis=1).argmin())]
            dvec = r.dirs()[k]
            v = q - r.pts[k]
            across.append(float(dvec[0] * v[1] - dvec[1] * v[0]))
            along.append(k)
        across = np.array(across)
        if np.abs(across).min() > r.hw - 0.1 and np.sign(across.min()) == np.sign(across.max()):
            continue                          # beside the carriageway: nothing in the way
        # the island is rebuilt ON the centre line and aligned with the road (the surveyed polygon
        # often sat slanted across one lane: user feedback, round 17); both lanes beside it ISLAND_LANE wide
        width = float(np.clip(across.max() - across.min(), *ISLAND_W))
        need = max(0.0, width / 2 + ISLAND_LANE - r.hw)
        if need > 0.05:
            need += 0.2
        s_ = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(r.pts, axis=0), axis=1))]
        a, b = s_[min(along)], s_[max(along)]
        if b - a < 2.0:
            m_ = 0.5 * (a + b)
            a, b = m_ - 1.0, m_ + 1.0
        if any(i[0] - ISLAND_LINES < b and a < i[1] + ISLAND_LINES for i in r.isles):
            continue                          # (two survey pieces of one island)
        if _mouth_in(roads, ri, a - ISLAND_TAPER * 0.5, b + ISLAND_TAPER * 0.5, s_):
            continue                          # a street joins here: no island across its mouth
        r.isles.append([float(a), float(b), width, False, (float(c[0]), float(c[1]))])
        count += 1
        if need <= 0.05:
            continue
        e = np.maximum(np.maximum(a - s_, s_ - b), 0.0)
        w = np.clip(1.0 - e / ISLAND_TAPER, 0.0, 1.0)
        w = w * w * (3 - 2 * w)
        r.island = np.maximum(r.island if r.island is not None else np.zeros(len(r.pts)), need * w)
        r.flare = np.maximum(r.flare if r.flare is not None else np.zeros(len(r.pts)), r.island)
    return count


def _mouth_in(roads, ri, a, b, s_):
    """Does another street end on road ri between arc lengths a and b (its end within hw + 4 m of
    the centre line)? Pieces of ri's own street do not count."""
    r = roads[ri]
    own = {c[0] for c in (getattr(r, "chain", None) or ())} | {ri}
    lo = max(0, int(np.searchsorted(s_, a)) - 1)
    hi = min(len(r.pts) - 1, int(np.searchsorted(s_, b)) + 1)
    if hi - lo < 1:
        return False
    A, B = r.pts[lo:hi], r.pts[lo + 1:hi + 1]
    box_lo, box_hi = r.pts[lo:hi + 1].min(axis=0) - r.hw - 6, r.pts[lo:hi + 1].max(axis=0) + r.hw + 6
    for rj, o in enumerate(roads):
        if rj in own or o.z is None or len(o.pts) < 2:
            continue
        for e in (o.pts[0], o.pts[-1]):
            if not (box_lo[0] <= e[0] <= box_hi[0] and box_lo[1] <= e[1] <= box_hi[1]):
                continue
            _, d, _ = _project_many(e[None], A, B)
            if d.min() < r.hw + 4.0:
                return True
    return False


def _ring_groups(roads, tol=0.5):
    """Roundabouts: the ring roads grouped by touching end points (one roundabout may be several
    OSM ways)."""
    ring = [ri for ri, r in enumerate(roads) if r.ring and len(r.pts) >= 2]
    parent = {ri: ri for ri in ring}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    ends = [(ri, roads[ri].pts[e]) for ri in ring for e in (0, -1)]
    for k, (a, p) in enumerate(ends):
        for b, q in ends[k + 1:]:
            if a != b and np.linalg.norm(p - q) < tol:
                parent[find(a)] = find(b)
    groups = {}
    for ri in ring:
        groups.setdefault(find(ri), []).append(ri)
    return list(groups.values())


def islands(roads):
    """Roundabout islands: [(centre, inner radius, (a, b, c) of the island plane z = a + b x + c y)].
    The ring is fitted as a circle around the mean of its points; the plane follows the ring's
    heights, so the island lies flush and flat between them."""
    out = []
    for ids in _ring_groups(roads):
        if any(roads[ri].z is None for ri in ids):
            continue
        pts = np.concatenate([roads[ri].pts for ri in ids])
        zs = np.concatenate([roads[ri].z for ri in ids])
        c = pts.mean(axis=0)
        rin = float(np.linalg.norm(pts - c, axis=1).mean()) - roads[ids[0]].hw
        if rin < 1.0:
            continue
        A = np.column_stack([np.ones(len(pts)), pts[:, 0] - c[0], pts[:, 1] - c[1]])
        a, b, cc = np.linalg.lstsq(A, zs, rcond=None)[0]
        out.append((c, rin, (float(a - b * c[0] - cc * c[1]), float(b), float(cc))))
    return out


def _flare_room(roads, index, ri, idx, margin=0.3):
    """Largest widening (<= the planned one) at points idx whose edges stay off other roads."""
    r = roads[ri]
    d = np.gradient(r.pts, axis=0)[idx]
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    left = np.column_stack([-d[:, 1], d[:, 0]])
    out = r.flare[idx].copy()
    # Roundabout islands: (centre, inner radius) of every ring; an edge must not reach into one.
    islands = [(o.pts.mean(axis=0), float(np.linalg.norm(o.pts - o.pts.mean(axis=0), axis=1).mean()) - o.hw)
               for o in roads if o.ring]
    for frac in np.linspace(1.0, 0.0, 11):
        test = np.flatnonzero(out >= r.flare[idx] * frac - 1e-9)
        if not len(test):
            break
        bad = np.zeros(len(test), bool)
        w = r.hw + r.flare[idx[test]] * frac
        for side in (-1.0, 1.0):
            e = r.pts[idx[test]] + side * left[test] * w[:, None]
            lo, hi = e.min(axis=0) - 1, e.max(axis=0) + 1
            pairs = [(oj, si) for oj, si in index.near(lo[0], lo[1], hi[0], hi[1])
                     if not (oj == ri or oj in r.linked or not (roads[oj].keep[si] or roads[oj].keep[si + 1]))]
            if pairs:
                segs = _Segs(roads, pairs)
                for c0, c1 in segs.chunks(e):
                    _, dist, _ = _project_many(e[c0:c1], segs.a, segs.b)
                    bad[c0:c1] |= (dist < segs.hw - margin).any(axis=1)
            for c, rin in islands:
                bad |= np.linalg.norm(e - c, axis=1) < rin + margin
        out[test[bad]] = r.flare[idx[test[bad]]] * max(frac - 0.1, 0.0)
    return out


def edge_distance(roads, index, x, y, reach=30.0):
    """Distance from each point to the nearest road edge (inf beyond reach)."""
    x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
    out = np.full(len(x), np.inf)
    for k, (px, py) in enumerate(zip(x, y)):
        p = np.array([[px, py]])
        for ri, si in index.near(px - reach, py - reach, px + reach, py + reach):
            r = roads[ri]
            _, dist, _ = _project(p, r.pts[si], r.pts[si + 1])
            out[k] = min(out[k], max(0.0, float(dist[0]) - r.hw))
    return out


def ground_influence(roads, index, x, y, shoulder=3.0):
    """Terrain target heights near roads for points (x, y) (any shape).

    Returns (weight, target): the terrain should become target where weight is 1
    (under the carriageway) and blend to the natural ground over the shoulder.
    """
    p = np.stack([x, y], -1)
    key = np.full(x.shape, np.inf)
    near = np.full(x.shape, np.inf)
    own = np.full(x.shape, -np.inf)
    target = np.zeros(x.shape)
    for ri, si in index.near(float(x.min()) - 1, float(y.min()) - 1, float(x.max()) + 1, float(y.max()) + 1):
        r = roads[ri]
        if not r.keep[si] and not r.keep[min(si + 1, len(r.keep) - 1)]:
            continue
        t, dist, off = _project(p, r.pts[si], r.pts[si + 1])
        hw = r.hw if r.flare is None else r.hw + r.flare[si] * (1 - t) + r.flare[si + 1] * t
        reach_hw = hw + SKIRT
        k = dist - reach_hw
        on = k <= 0
        # On a carriageway: the most important road, and of equal ones the nearest segment by
        # centre distance (a segment further along with a wide rounded corner reaches the point
        # too, but its height is that of a point metres away).
        better = (on & ((r.rank > own) | ((r.rank == own) & (dist < near)))) | \
                 (~on & (own == -np.inf) & (k < key) & (k < shoulder))
        if not better.any():
            continue
        zs = r.surface_z(si, t, off) - SINK
        edge_drop = np.where(np.abs(off) > hw, (np.abs(off) - hw) / SKIRT * 0.10, 0.0)
        key[better] = k[better]
        near[better & on] = dist[better & on]
        own[better & on] = r.rank
        # (was 10 cm more at the skirt end: a wheel leaving the edge dropped ~10 cm onto the grass)
        target[better] = (zs - np.clip(edge_drop * 0.3, 0, 0.03))[better]
    s = np.clip(1.0 - key / shoulder, 0.0, 1.0)
    weight = np.where(key <= 0, 1.0, s * s * (3 - 2 * s))
    weight[np.isinf(key)] = 0.0
    return weight, target


# -- road surface meshes -------------------------------------------------------
def road_material(r: Road, mark: str = "") -> str:
    """Material of a ribbon piece. mark: marking code of the piece (see assign_markings), e.g. 'd6e1c0'."""
    if r.surface == "gravel":
        return "road_gravel"
    if r.ring:
        return f"road_ring_w{int(round(r.width * 2))}"
    if not r.marked or (not r.oneway and r.lanes == 1):
        # (a two-way road tagged lanes=1 is a single-track road: no centre line in Switzerland)
        return f"road_plain_w{int(round(r.width * 2))}"
    suffix = f"_m{mark}" if mark else ""
    if r.oneway:
        return f"road_ow{min(r.lanes, 3)}_w{int(round(r.width * 2))}{suffix}"
    lanes = "4" if r.lanes >= 4 else ""
    return f"road_2way{lanes}_w{int(round(r.width * 2))}{suffix}"


SIGHT_EYE = 1.0        # eye and object height (m) for the overtaking sight distance
SIGHT_PER_KMH = 3.5    # required overtaking sight distance: this many metres per km/h of the limit
SIGHT_MAX = 450.0
SOLID_MIN = 40.0       # shortest Sicherheitslinie (m); dashed pieces shorter than DASH_MIN become solid
DASH_MIN = 80.0
WARN_LEN = 48.0        # Vorwarnlinie length before a Sicherheitslinie (8 periods of 4/2)


def _sight(P, z, clear, step=6):
    """Overtaking sight distance ahead of every point of a polyline P (k, 2) with heights z: the line of
    sight from SIGHT_EYE over the road to an object SIGHT_EYE high must stay within `clear` m of the road
    beside the chord (bends) and above the road surface (crests)."""
    n = len(P)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    out = np.full(n, SIGHT_MAX)
    for i in range(0, n, step):
        j_end = int(np.searchsorted(s, s[i] + SIGHT_MAX))
        best = SIGHT_MAX        # (the street ending ahead is no obstruction: what follows is unknown here)
        for j in range(i + 8, min(j_end, n - 1) + 1, 6):
            a, b = P[i], P[j]
            ab = b - a
            L = float(np.hypot(*ab))
            if L < 1e-6:
                continue
            mid = P[i + 1:j]
            lat = np.abs(ab[0] * (mid[:, 1] - a[1]) - ab[1] * (mid[:, 0] - a[0])) / L
            t = np.clip(((mid - a) @ ab) / (L * L), 0, 1)
            sight_z = (z[i] + SIGHT_EYE) + t * (z[j] - z[i])
            if lat.max(initial=0) > clear or np.any(sight_z < z[i + 1:j] + 0.05):
                best = s[j] - s[i]
                break
        out[i:i + step] = best
    return out


def mark_bus_streets(roads, nodes, near=20.0, least=100.0) -> int:
    """Residential streets a bus line runs through have a centre line like a main road (Bahnhofstrasse in
    none was drawn). By street name: at least `least` m long, two lanes wide, a bus stop beside it."""
    stops = np.array([p for _, t, p in nodes if t.get("highway") == "bus_stop"
                      or (t.get("public_transport") == "platform" and t.get("bus") == "yes")], float).reshape(-1, 2)
    if not len(stops):
        return 0
    by = {}
    for r in roads:
        if r.name and r.kind in ("residential", "unclassified") and not r.oneway and r.surface == "asphalt" and r.width >= 5.4:
            by.setdefault(r.name, []).append(r)
    n = 0
    for rs in by.values():
        P = np.concatenate([r.pts for r in rs])
        if sum(len(r.pts) - 1 for r in rs) * STEP < least:
            continue
        if min(float(np.hypot(*(P - s).T).min()) for s in stops) > near:
            continue
        for r in rs:
            r.marked, r.lanes = True, max(r.lanes, 2)
            n += 1
    return n


ZEBRA_FREE = 0.8        # m: lines end this far before the bars of a crossing


def assign_markings(roads):
    """Per-point marking code of every marked two-way road, along whole streets (Road.mark):
    centre line d3 (built-up) / d6 (outside) / sl (Sicherheitslinie where the overtaking sight distance
    in either direction is too short) / vw (Vorwarnlinie before it); e1 = edge lines (outside built-up
    areas only), c<x> = yellow Velostreifen (l, r, b, 0)."""
    for chain in chains(roads):
        rs = [roads[ri] for ri, _ in chain]
        if not any(r.marked and r.z is not None for r in rs):
            continue
        pts = [roads[ri].pts[::-1] if rev else roads[ri].pts for ri, rev in chain]
        zs = [roads[ri].z[::-1] if rev else roads[ri].z for ri, rev in chain]
        P, Z = np.concatenate(pts), np.concatenate(zs)
        hw = np.concatenate([np.full(len(p), roads[ri].hw) for (ri, _), p in zip(chain, pts)])
        lim = np.concatenate([(speed_limit(roads[ri])[::-1] if rev else speed_limit(roads[ri]))
                              for ri, rev in chain])
        urb = np.concatenate([(roads[ri].urban[::-1] if rev else roads[ri].urban)
                              if roads[ri].urban is not None and len(roads[ri].urban) == len(roads[ri].pts)
                              else np.zeros(len(roads[ri].pts), bool) for ri, rev in chain])
        clear = float(np.median(hw)) + 2.5
        fwd = _sight(P, Z, clear)
        back = _sight(P[::-1], Z[::-1], clear)[::-1]
        need = np.minimum(SIGHT_PER_KMH * lim, SIGHT_MAX - 1)
        solid = (np.minimum(fwd, back) < need) & ~urb
        # tidy: no short solid bits, no short dashed gaps between solids
        for run in _runs(solid):
            if (run.stop - run.start) * STEP < SOLID_MIN:
                solid[run] = False
        for run in _runs(~solid):
            if run.start > 0 and run.stop < len(solid) and (run.stop - run.start) * STEP < DASH_MIN:
                solid[run] = True
        code = np.where(urb, "d3", "d6").astype(object)
        code[solid] = "sl"
        warn = int(WARN_LEN / STEP)
        for run in _runs(solid):
            for a, b in ((max(0, run.start - warn), run.start), (run.stop, min(len(code), run.stop + warn))):
                sel = slice(a, b)
                code[sel] = np.where(code[sel] == "sl", "sl", np.where(urb[sel], code[sel], "vw"))
        k = 0
        for (ri, rev), p in zip(chain, pts):
            r = roads[ri]
            c = code[k:k + len(p)]
            u = urb[k:k + len(p)]
            if rev:
                c, u = c[::-1], u[::-1]
            cyc = {"both": "b", "left": "l", "right": "r"}.get(r.cycle, "0")
            r.mark = np.array([f"{cc}e{0 if uu else 1}c{cyc}" for cc, uu in zip(c, u)], dtype=object)
            if r.isles:
                s_ = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(r.pts, axis=0), axis=1))]
                for isle in r.isles:
                    near = (s_ > isle[0] - ISLAND_TAPER) & (s_ < isle[1] + ISLAND_TAPER)
                    isle[3] = bool(near.any() and any(m[3] == "1" for m in r.mark[near]))
                    r.mark[near] = [f"noe0{m[4:]}" for m in r.mark[near]]
            if r.zebras:              # (no centre, edge or cycle line runs through the bars of a crossing)
                s_ = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(r.pts, axis=0), axis=1))]
                for s0, half in r.zebras:
                    r.mark[np.abs(s_ - s0) <= half + ZEBRA_FREE] = "noe0c0"
            k += len(p)


def drawn(r) -> np.ndarray:
    """Per point: is the road's ribbon built here (the segment i, i+1 exists where both are)?
    Not inside a more important road (keep), not on a parking lot or square that is the surface
    there (paved), and never a lone point (a run of one point has no segment)."""
    keep = r.keep.copy() if r.keep is not None else np.ones(len(r.pts), bool)
    if r.paved is not None:      # on a parking lot or square the paved area is the surface
        keep &= ~(r.paved & np.r_[r.paved[1:], True] & np.r_[True, r.paved[:-1]])
    for run in _runs(keep):
        if run.stop - run.start < 2:
            keep[run.start:run.stop] = False
    return keep


def driven(r) -> np.ndarray:
    """Per point: can a car drive on this road here? Like drawn(), but a piece on a square or parking
    lot (paved) counts: the paving is its surface there, and a house must not stand in it either."""
    keep = r.keep.copy() if r.keep is not None else np.ones(len(r.pts), bool)
    for run in _runs(keep):
        if run.stop - run.start < 2:
            keep[run.start:run.stop] = False
    return keep


SCRAP = 10      # points: a road seen for no longer than this between two others carries no lines


def bare_scraps(marks, keep):
    """No lines on the short rest of a road that shows between two others (a link between two
    carriageways): its strokes would lie crosswise in the middle of their lines."""
    marks = marks.copy()
    for run in _runs(keep):
        if run.start > 0 and run.stop < len(keep) and run.stop - run.start <= SCRAP:
            marks[run] = "noe0c0"
    return marks


def ribbons(roads, chunk_len=160.0, index=None):
    """Yield (name, Mesh) road surface pieces of at most chunk_len metres (Z up, local frame). Pieces
    also end where the marking changes (Swiss line types along the road, see assign_markings)."""
    index = index or SegmentIndex(roads)
    if any(r.marked and r.z is not None and r.mark is None for r in roads):
        assign_markings(roads)
    ease_lanes(roads)
    for ri, r in enumerate(roads):
        if r.z is None:
            continue
        keep = drawn(r)
        marks = r.mark if r.mark is not None and len(r.mark) == len(r.pts) else np.full(len(r.pts), "", object)
        if r.marked and not r.ring:
            marks = bare_scraps(marks, keep)
        for run in _runs(keep):
            idx = np.arange(run.start, run.stop)
            if len(idx) < 2:
                continue
            # split where the marking code changes (segment i..i+1 takes the code of point i)
            cuts = [0] + [k for k in range(1, len(idx) - 1) if marks[idx[k]] != marks[idx[k - 1]]] + [len(idx) - 1]
            for a, b in zip(cuts[:-1], cuts[1:]):
                part = idx[a:b + 1]
                mat = road_material(r, marks[part[0]])
                per = int(chunk_len / STEP)
                for c0 in range(0, len(part) - 1, per):
                    sel = part[c0:c0 + per + 1]
                    if len(sel) >= 2:
                        yield f"{ri}_{run.start}_{a + c0}", r, _ribbon(roads, index, ri, sel, mat)


def _ribbon(roads, index, ri, sel, mat) -> Mesh:
    r = roads[ri]
    pts = r.pts[sel]
    left = np.column_stack([-r.dirs()[sel, 1], r.dirs()[sel, 0]])
    hwp = r.hw + (r.flare[sel] if r.flare is not None else 0.0) * np.ones(len(sel))
    # surface columns: the carriageway -hw..hw carries the marked texture; where the road is wider
    # (junction rounding, room around a traffic island) the extra strips out to hwp are plain asphalt
    # with world UVs (the marked texture clamped at its edge was stretched into streaks there)
    core = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    lane = r.lane_hw[sel] if r.lane_hw is not None and len(r.lane_hw) == len(r.pts) else np.full(len(sel), r.hw)
    co = np.column_stack([-hwp, core[None, :] * lane[:, None], hwp])
    # beside another road at another level (level_cuts) the ribbon ends at the line between the two,
    # where the retaining wall stands (level_walls); its skirt there drops straight into the wall
    sko_r, sko_l = -(hwp + SKIRT), hwp + SKIRT
    cut_r = cut_l = np.zeros(len(sel), bool)
    if r.cut is not None and len(r.cut) == len(r.pts):
        c_lo, c_hi = r.cut[sel, 0], r.cut[sel, 1]
        co = np.clip(co, c_lo[:, None], c_hi[:, None])
        cut_r, cut_l = c_lo > sko_r, c_hi < sko_l
        sko_r, sko_l = np.where(cut_r, c_lo, sko_r), np.where(cut_l, c_hi, sko_l)
    _, zc = section(roads, index, ri, sel, core, off=co)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    s0 = float(np.sum(np.linalg.norm(np.diff(r.pts[:sel[0] + 1], axis=0), axis=1))) if sel[0] > 0 else 0.0
    camber = 0.0 if r.oneway else CAMBER
    from ..textures import tile_m
    tile = tile_m(mat)
    m = Mesh()
    part = m.part(mat)
    n_off = co.shape[1] + 2
    # skirts: beside the edges, dipping into the terrain (and under any more important road)
    skirt_xy = np.concatenate([pts + left * sko_r[:, None], pts + left * sko_l[:, None]])
    skirt_z = np.r_[zc[:, 0] - np.where(cut_r, 0.3, 0.12), zc[:, -1] - np.where(cut_l, 0.3, 0.12)]
    if not r.bridge:
        skip = _parted(r, sel, 1)
        skirt_z = _capped(roads, index, ri, skirt_xy, skirt_z, None if skip is None else np.tile(skip, (2, 1)))
        skirt_z = _under_others(roads, index, ri, skirt_xy, skirt_z)
    if not r.bridge:       # the hard rule once more, on exactly the vertices written (validate.check_cover)
        xy = np.concatenate([(pts[:, None] + left[:, None] * co[:, :, None]).reshape(-1, 2), skirt_xy])
        zz = np.concatenate([zc.ravel(), skirt_z])
        zo = owner_surface(roads, index, ri, xy, margin=0.0, skip=None if skip is None else np.concatenate(
            [np.repeat(skip, co.shape[1], axis=0), np.tile(skip, (2, 1))]))
        wall = np.concatenate([_at_wall(r, sel, co).ravel(), _at_wall(r, sel, co[:, :1]).ravel(), _at_wall(r, sel, co[:, -1:]).ravel()])
        over = ~np.isnan(zo) & (zz > zo) & (zz - zo < np.where(wall, LOW_WALL, WARP_MAX))
        zz = np.where(over, zo - 0.002, zz)
        zc, skirt_z = zz[:zc.size].reshape(zc.shape), zz[zc.size:]
    elif len(pts) > 4 and r.cut is None:       # single points of a deck out of line with both neighbours (a ramp's edge
        d = zc[1:-1] - (zc[:-2] + zc[2:]) / 2    # laid on the deck it leaves: a 15 cm notch on the Hardbruecke)
        zc[1:-1] -= np.where(np.abs(d) > 0.035, d, 0.0) * 0.75
    sk_l, sk_r = skirt_z[:len(pts)], skirt_z[len(pts):]
    # cross slope at each surface point from the heights themselves (camber, superelevation, tilt):
    # the normals follow a banked curve instead of showing a crown that is not there
    dzdo = np.gradient(zc, axis=1) / np.maximum(np.gradient(co, axis=1), 1e-6)
    if camber:   # at the crown the two halves meet: keep its slope 0 if both sides fall away
        mid = co.shape[1] // 2
        a, b = dzdo[:, mid - 1], dzdo[:, mid + 1]
        dzdo[:, mid] = np.where(a * b < 0, 0.0, dzdo[:, mid])
        dzdo[:, mid - 1] = (zc[:, mid] - zc[:, mid - 1]) / np.maximum(co[:, mid] - co[:, mid - 1], 1e-6)
        dzdo[:, mid + 1] = (zc[:, mid + 1] - zc[:, mid]) / np.maximum(co[:, mid + 1] - co[:, mid], 1e-6)
        dzdo[:, 1], dzdo[:, -2] = dzdo[:, 2], dzdo[:, -3]
        dzdo[:, 0], dzdo[:, -1] = dzdo[:, 1], dzdo[:, -2]
    slope = np.column_stack([dzdo[:, 0], dzdo, dzdo[:, -1]])
    for i in range(len(pts)):
        # skirt, seven surface points, skirt
        offs = np.r_[sko_r[i], co[i], sko_l[i]]
        zz = np.r_[sk_l[i], zc[i], sk_r[i]]
        for k, (o, z_) in enumerate(zip(offs, zz)):
            xy = pts[i] + left[i] * o
            part.positions.append((float(xy[0]), float(xy[1]), float(z_)))
            g = float(np.clip(slope[i, k], -0.2, 0.2))
            part.normals.append((float(-left[i, 0] * g), float(-left[i, 1] * g), 1.0))
            # u across the road WITHOUT the junction rounding: the edge lines stay straight and end
            # at the other road (as painted in reality) instead of following the rounded corner
            # into a V against the other road's line; the rounding itself is plain asphalt.
            u = np.clip((o + lane[i]) / (2 * lane[i]), 0.0, 1.0)
            if k in (0, n_off - 1):   # skirt: mirror the plain strip beside the edge (no stretched streaks)
                u = 0.2 / (2 * hwp[i]) if k == 0 else 1.0 - 0.2 / (2 * hwp[i])
            if r.uv[1] < 0:           # piece drawn against the street's direction: same texture side
                u = 1.0 - u
            part.uvs.append((float(u), float((r.uv[0] + r.uv[1] * (s0 + s[i])) / tile)))
    wide = (hwp - lane) > 1e-3
    split = mat != "road_gravel"     # gravel has no markings: one part
    for i in range(len(pts) - 1):
        for k in range(n_off - 1):
            if split and k in (1, n_off - 3):       # the widened strips: own part below
                continue
            a = i * n_off + k
            b = a + 1
            c = a + n_off
            d = c + 1
            # Counter-clockwise seen from above: offsets grow to the left of travel.
            part.indices.append((a, c, b))
            part.indices.append((b, c, d))
    _fix_winding(part)
    if split and wide.any():
        sp = m.part("pave_asphalt")
        for i in range(len(pts) - 1):
            if not (wide[i] or wide[i + 1]):
                continue
            for k in (1, n_off - 3):
                base = len(sp.positions)
                for ii in (i, i + 1):
                    for kk in (k, k + 1):
                        x, y, z_ = part.positions[ii * n_off + kk]
                        sp.positions.append((x, y, z_))
                        sp.normals.append(part.normals[ii * n_off + kk])
                        sp.uvs.append((x / 12.0, y / 12.0))
                sp.indices.append((base, base + 2, base + 1))
                sp.indices.append((base + 1, base + 2, base + 3))
        _fix_winding(sp)
    return m


def _under_others(roads, index, ri, pts, z, gap=0.03):
    """Skirt points that lie on another road's carriageway (a side road's mouth beside a main road,
    the next piece in a bend) go just under its surface: a skirt is never a lip to drive over."""
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    z = z.copy()
    pairs = []
    for oj, si in index.near(lo[0] - 1, lo[1] - 1, hi[0] + 1, hi[1] + 1):
        o = roads[oj]
        if oj == ri or o.z is None or o.keep is None or not (o.keep[si] and o.keep[si + 1]):
            continue
        pairs.append((oj, si))
    if not pairs or not len(pts):
        return z
    segs = _Segs(roads, pairs)
    t, dist, off = _project_many(pts, segs.a, segs.b)
    ON = dist < segs.half_width(t) - 0.05
    for k in np.flatnonzero(ON.any(axis=0)):     # in the order of the segments: each sees the last
        oj, si = pairs[k]
        on = ON[:, k]
        zs = roads[oj].surface_z(si, t[on, k], off[on, k]) - gap
        cur = z[on]
        z[on] = np.where((cur > zs) & (cur - zs < WARP_MAX), zs, cur)
    return z


def _fix_winding(part):
    p = np.asarray(part.positions)
    idx = np.asarray(part.indices)
    n = np.cross(p[idx[:, 1]] - p[idx[:, 0]], p[idx[:, 2]] - p[idx[:, 0]])
    flip = n[:, 2] < 0
    idx[flip] = idx[flip][:, [0, 2, 1]]
    part.indices = [tuple(map(int, t)) for t in idx]


# -- grade separation: deck joints, deck clearance, roads side by side at two levels --------------
CLEAR = 4.0             # headroom (m) under a bridge deck (its underside, DECK below the surface) over a road
CLEAR_GRADE = 0.05      # mean grade of the vertical curves that lift a deck (smoothstep: peak 1.5 x)
CLEAR_GRADE_MAX = 0.12  # never steeper: what is left stays low and is counted (validate.check_clearance)
CLEAR_PLATEAU = 1.5     # m of full lift kept on both sides of every point that needs it
CLEAR_SPARE = 0.08      # decks are lifted this much above CLEAR
CROSSING = 0.85         # |cos| between two roads below this: one crosses the other
JOINT_MAX = 2.5         # a road end within this height of the deck it ends on is a junction (else it passes)
LEVEL_MIN = WARP_MAX    # carriageways this far apart in height are two levels (laid onto each other below)
LEVEL_NEAR = 1.8        # ... side by side when their edges are closer than this (1.0: the wall ended where the strip got wider)
LEVEL_PARALLEL = 0.7    # |cos| above this: side by side
LEVEL_K = 21            # cross samples over a carriageway
LEVEL_KEEP = 1.0        # a cut never leaves less than this width (m)
LOW_WALL = 0.15         # m: two carriageways less than this apart in height: no parapet between them
WALL_GAP = 0.3          # m from the next wall: an open step the upper road closes itself (_level_lines)
LEVEL_WALL = 0.25       # parapet on top of a level wall: thickness (height PARAPET[1])


def _drawn_all(roads):
    return [drawn(r) if r.z is not None and len(r.pts) > 1 else np.zeros(len(r.pts), bool) for r in roads]


def _level_samples(roads, index, dw, ri, sel, offs, near=0.0, cut=False):
    """Cross samples of road ri at points sel and signed offsets offs (m, k) against the drawn
    carriageways (+ near) of all other roads in `index` (SegmentIndex with bridges) except its linked
    pieces and tunnels. Returns (xy (m*k, 2), rows, other road, margin (its half width - distance,
    with cut=True to its level cut too), its surface z there, |cos| of the two directions)."""
    r = roads[ri]
    d = r.dirs()[sel]
    left = np.column_stack([-d[:, 1], d[:, 0]])
    xy = (r.pts[sel, None, :] + left[:, None, :] * offs[..., None]).reshape(-1, 2)
    lo, hi = xy.min(axis=0) - near - 1.0, xy.max(axis=0) + near + 1.0
    pairs = [(oj, si) for oj, si in index.near(lo[0], lo[1], hi[0], hi[1])
             if oj != ri and oj not in r.linked and bool(roads[oj].tunnel) == bool(r.tunnel) and roads[oj].z is not None
             and dw[oj][si] and dw[oj][si + 1]]
    empty = np.zeros(0, int), np.zeros(0, int), np.zeros(0), np.zeros(0), np.zeros(0)
    if not pairs:
        return (xy, *empty)
    segs = _Segs(roads, pairs)
    sd = segs.b - segs.a
    sd = sd / np.maximum(np.linalg.norm(sd, axis=1, keepdims=True), 1e-9)
    if cut:
        c_lo, c_hi = np.full(len(pairs), -np.inf), np.full(len(pairs), np.inf)
        for k, (oj, si) in enumerate(pairs):
            c = roads[oj].cut
            if c is not None and len(c) == len(roads[oj].pts):
                c_lo[k], c_hi[k] = max(c[si, 0], c[si + 1, 0]), min(c[si, 1], c[si + 1, 1])
    acc = [[], [], [], [], []]
    for c0, c1 in segs.chunks(xy):
        t, dist, off = _project_many(xy[c0:c1], segs.a, segs.b)
        marg = segs.half_width(t) - dist
        if cut:
            marg = np.minimum(marg, np.minimum(off - c_lo, c_hi - off))
        rr, cc = np.nonzero(marg > -near)
        for lst, v in zip(acc, (rr + c0, cc, t[rr, cc], off[rr, cc], marg[rr, cc])):
            lst.append(v)
    rows, cols, t, off, marg = (np.concatenate(v) for v in acc)
    z = np.empty(len(rows))
    for k in np.unique(cols):
        m = cols == k
        oj, si = pairs[k]
        z[m] = roads[oj].surface_z(si, t[m], off[m])
    dx = np.repeat(d, offs.shape[1], axis=0)
    par = np.abs((dx[rows] * sd[cols]).sum(axis=1))
    other = np.asarray([p[0] for p in pairs], int)[cols]
    return xy, rows, other, marg, z, par


def _end_points(roads):
    E, who = [], []
    for ri, r in enumerate(roads):
        if r.z is not None and len(r.pts) > 1:
            E += [r.pts[0], r.pts[-1]]
            who += [ri, ri]
    return np.asarray(E, float).reshape(-1, 2), np.asarray(who, int)


def _deck_joints(roads, index):
    """Where a road ends on a bridge deck, or a bridge ends on another road, that end takes the surface
    height it meets (eased in along its street). Bridges are left out of the junction pinning, so two
    decks of one viaduct meeting at a node stood 1.1 m apart (Basel, Heuwaage: counted as a deck 1.1 m
    over a road). Both ending at the same node: the less important one gives way. Returns ends pinned."""
    dw = _drawn_all(roads)
    n = 0

    def through(k, p):
        """Road k's street runs on at p (it is no end of the street)."""
        o = roads[k]
        if min(np.linalg.norm(p - o.pts[0]), np.linalg.norm(p - o.pts[-1])) >= 1.0:
            return True
        return any(min(np.linalg.norm(p - roads[j].pts[0]), np.linalg.norm(p - roads[j].pts[-1])) < 0.3 for j in o.linked)
    order = sorted(range(len(roads)), key=lambda k: _key(roads, k), reverse=True)
    # first round: ends that already lie right are held, or the correction of the street's next end drags
    # them along (a ramp through a node in the middle of a bridge: 37 cm step). Second round: the others.
    for hold, ri in [(h, k) for h in (True, False) for k in order]:
        r = roads[ri]
        if r.z is None or r.tunnel or len(r.pts) < 2:
            continue
        for end in (0, len(r.pts) - 1):
            p = r.pts[end]
            best = None
            mine = (through(ri, p), _key(roads, ri))
            for oj, si in index.near(p[0] - 1, p[1] - 1, p[0] + 1, p[1] + 1):
                o = roads[oj]
                if oj == ri or oj in r.linked or o.tunnel or o.z is None or not (r.bridge or o.bridge):
                    continue
                if not (dw[oj][si] or dw[oj][si + 1]):
                    continue
                t, dist, off = _project(p[None, :], o.pts[si], o.pts[si + 1])
                if dist[0] >= o.hw - 0.2:
                    continue
                at_end = min(np.linalg.norm(p - o.pts[0]), np.linalg.norm(p - o.pts[-1])) < 1.0
                if at_end and (through(oj, p), _key(roads, oj)) < mine:
                    continue            # both end here: the less important one gives way (a carriageway that
                                        # runs on never to a ramp that ends on it: Hardbruecke, 0.6 m hump)
                cand = (_key(roads, oj), -dist[0], oj, si, float(t[0]), float(off[0]))
                if best is None or cand[:2] > best[:2]:
                    best = cand
            if best is None:
                continue
            _, _, oj, si, t, off = best
            dz = float(roads[oj].surface_z(si, t, off)) - 0.01 - float(r.z[end])
            if hold and abs(dz) <= 0.03 and r.pinned is not None and len(r.pinned) == len(r.pts):
                r.pinned[end] = True
            if hold or not 0.03 < abs(dz) < JOINT_MAX:
                continue
            anchors = np.zeros(len(r.pts), bool)
            anchors[end] = True
            _blend_in(roads, ri, anchors, np.where(anchors, dz, 0.0))
            if r.pinned is not None and len(r.pinned) == len(r.pts):
                r.pinned[end] = True
            n += 1
    return n


def deck_headroom(roads, index, bi, dw=None):
    """Per point of bridge bi: the smallest headroom (m) under its deck (underside DECK below the
    surface, parapets included) over the carriageway of a road that crosses under it; NaN where none
    does. Roads joined to the bridge (an end on it, or its end on them) do not count near that joint."""
    B = roads[bi]
    dw = dw if dw is not None else _drawn_all(roads)
    n = len(B.pts)
    head = np.full(n, np.nan)
    reach = B.hw + SKIRT + PARAPET[0]
    u = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    E, who = _end_points(roads)
    bE = np.array([B.pts[0], B.pts[-1]])
    joints = {}
    idx = np.flatnonzero(dw[bi]) if dw[bi].any() else np.arange(n)
    for w0 in range(0, len(idx), 48):
        sel = idx[w0:w0 + 48]
        offs = u[None, :] * reach * np.ones((len(sel), 1))
        xy, rows, other, marg, zo, par = _level_samples(roads, index, dw, bi, sel, offs)
        if not len(rows):
            continue
        zb = B.cross_z(sel, offs).ravel()[rows]
        h = zb - DECK - zo
        keep = (par < CROSSING) & (marg > 0) & (zo < zb + 0.3)     # (not a road passing above the deck)
        for oj in np.unique(other[keep]):
            if oj not in joints:
                o = roads[oj]
                pts = [q for q, w in zip(E, who) if w == oj and np.min(np.hypot(*(B.pts - q).T)) < B.hw + 2.0]
                pts += [q for q in bE if np.min(np.hypot(*(o.pts - q).T)) < o.hw + 2.0]
                # (a way crossing the deck end at the deck's level, anywhere across its width: a path
                # along the abutment 3.8 m from the end point read as -1 m headroom, Hauptstrasse)
                if o.z is not None:
                    for q, zq in ((B.pts[0], B.z[0]), (B.pts[-1], B.z[-1])):
                        d = np.hypot(*(o.pts - q).T)
                        j = int(d.argmin())
                        if d[j] < o.hw + B.hw + 1.0 and abs(o.z[j] - zq) < 0.5:
                            pts.append(q)
                joints[oj] = (np.asarray(pts, float).reshape(-1, 2), B.hw + o.hw + 10.0)
            jp, jr = joints[oj]
            if len(jp):
                m = keep & (other == oj)
                q = xy[rows[m]]
                near_joint = np.min(np.hypot(q[:, None, 0] - jp[None, :, 0], q[:, None, 1] - jp[None, :, 1]), axis=1) < jr
                keep[np.flatnonzero(m)[near_joint]] = False
        if not keep.any():
            continue
        pt = sel[rows[keep] // offs.shape[1]]
        hv = h[keep]
        np.fmin.at(head, pt, hv)
    return head


def deck_clearance(roads, index):
    """Lift every bridge deck that crosses another carriageway with less than CLEAR headroom: a smooth
    hump (vertical curves of CLEAR_GRADE mean grade, never steeper than CLEAR_GRADE_MAX) over the
    crossing, fading out before the ends of the deck run and before any road that joins it. The road
    below is never moved (bridges are no junction owners). Returns (decks lifted, max lift, crossings
    that could not be lifted enough)."""
    dw = _drawn_all(roads)
    E, who = _end_points(roads)
    done = set()
    lifted, top, short = 0, 0.0, 0
    smooth = lambda f: f * f * (3 - 2 * f)  # noqa: E731
    for bi, B in enumerate(roads):
        if bi in done or not B.bridge or B.tunnel or B.z is None or len(B.pts) < 2 or not dw[bi].any():
            continue
        parts, s = _chain_view(roads, bi)
        br = np.concatenate([np.full(len(o), roads[rj].bridge and not roads[rj].tunnel) for rj, o in parts])
        piece = np.concatenate([np.full(len(o), rj) for rj, o in parts])
        mine = np.flatnonzero(piece == bi)
        a = mine[0]
        while a > 0 and br[a - 1]:
            a -= 1
        b = mine[-1]
        while b < len(br) - 1 and br[b + 1]:
            b += 1
        run = np.arange(a, b + 1)
        members = set(int(k) for k in piece[run])
        done |= members
        need = np.full(len(s), np.nan)
        at = 0
        for rj, o in parts:
            if rj in members and roads[rj].z is not None:
                h = deck_headroom(roads, index, rj, dw)
                # (a little over CLEAR: a deck lifted to exactly 4.0 m touched the wall rule's
                # WALL_HEAD over the road below and its underside was cut out there)
                need[at:at + len(o)] = CLEAR + CLEAR_SPARE - h[o]
            at += len(o)
        req = run[np.isfinite(need[run]) & (need[run] > 0.02)]
        if not len(req):
            continue
        # anchors: the ends of the deck run and every road end that joins it at deck level
        zc = np.concatenate([roads[rj].z[o] for rj, o in parts])
        P = np.concatenate([roads[rj].pts[o] for rj, o in parts])
        hwc = np.concatenate([np.full(len(o), roads[rj].hw) for rj, o in parts])
        anc = np.zeros(len(s), bool)
        anc[[a, b]] = True
        linked = set(members) | {k for m in members for k in roads[m].linked}
        ok = np.array([w not in linked and not roads[w].tunnel for w in who], bool)
        if ok.any():
            Ez = np.array([roads[w].z[0] if np.allclose(q, roads[w].pts[0]) else roads[w].z[-1]
                           for q, w in zip(E[ok], who[ok])])
            Eq = E[ok]
            for k in run:
                dd = np.hypot(Eq[:, 0] - P[k, 0], Eq[:, 1] - P[k, 1])
                if np.any((dd < hwc[k] + 1.0) & (np.abs(Ez - zc[k]) < JOINT_MAX)):
                    anc[k] = True
        sa = s[anc & (np.arange(len(s)) >= a) & (np.arange(len(s)) <= b)]
        lift = np.zeros(len(s))
        for k in req:
            left_room = s[k] - sa[sa <= s[k]].max() - CLEAR_PLATEAU if (sa <= s[k]).any() else 0.0
            right_room = sa[sa >= s[k]].min() - s[k] - CLEAR_PLATEAU if (sa >= s[k]).any() else 0.0
            room = min(left_room, right_room)
            n_ok = min(need[k], max(0.0, room) * CLEAR_GRADE_MAX / 1.5)
            if need[k] - n_ok > 0.05:
                short += 1
            if n_ok <= 0.0:
                continue
            fl = min(n_ok / CLEAR_GRADE, max(left_room, 1e-3))
            fr = min(n_ok / CLEAR_GRADE, max(right_room, 1e-3))
            ds = s[run] - s[k]
            f = np.where(ds < 0, 1.0 - (-ds - CLEAR_PLATEAU) / fl, 1.0 - (ds - CLEAR_PLATEAU) / fr)
            lift[run] = np.maximum(lift[run], n_ok * smooth(np.clip(f, 0.0, 1.0)))
        if not lift.any():
            continue
        at = 0
        for rj, o in parts:
            if rj in members and roads[rj].z is not None:
                roads[rj].z[o] = roads[rj].z[o] + lift[at:at + len(o)]
            at += len(o)
        lifted += 1
        top = max(top, float(lift.max()))
    return lifted, top, short


UNDER_PRIO = 3       # ways up to this class end at a bridge without room for them
UNDER_ROOM = 2.5     # m: less than this between way and deck underside is no underpass


def cut_under_decks(roads, index):
    """A track or service way mapped as passing under a bridge (no OSM node shared with it) whose ground
    is as high as the deck was built right across the carriageway (Hauptstrasse, Cheibenlochweg: the
    terrain model has no underpass there). It ends in front of the bridge. Returns the ways cut."""
    dw = _drawn_all(roads)
    cut = set()
    for bi, B in enumerate(roads):
        if not B.bridge or B.tunnel or B.z is None or B.nodes is None or not dw[bi].any():
            continue
        reach = B.hw + SKIRT + PARAPET[0] + 0.6
        lo, hi = B.pts.min(axis=0) - reach, B.pts.max(axis=0) + reach
        for oj in sorted({j for j, _ in index.near(lo[0], lo[1], hi[0], hi[1])}):
            o = roads[oj]
            if (oj == bi or oj in B.linked or o.bridge or o.tunnel or o.on_route or o.priority > UNDER_PRIO
                    or o.priority >= B.priority or o.z is None or o.nodes is None):
                continue
            if np.hypot(*(o.nodes[:, None] - B.nodes[None]).transpose(2, 0, 1)).min() < 0.3:
                continue                                  # a real junction with the bridge
            d = np.hypot(*(o.pts[:, None] - B.pts[None]).transpose(2, 0, 1))
            k = d.argmin(axis=1)
            d = d[np.arange(len(k)), k]
            inner = (k > 0) & (k < len(B.pts) - 1)        # (beside the deck's length, not off its ends)
            room = B.z[k] - DECK - o.z
            if not ((d < 1.0) & inner & (room < UNDER_ROOM) & (room > -DECK - 2.0)).any():
                continue
            keep = o.keep.copy() if o.keep is not None else np.ones(len(o.pts), bool)
            keep &= ~((d < reach + o.hw * 0.5) & (room < UNDER_ROOM) & (room > -DECK - 2.0))
            o.keep = keep
            cut.add(oj)
    return len(cut)


TUNNEL_COVER = 5.0      # m from a tunnel road up to a street over it: the vault (crown >= 4.7 m) keeps
                        # validate.WALL_HEAD over the carriageway edges (Basel Nauentunnel: 4.55 m, the
                        # squeezed vault stood 3.5 m over its own lanes and was cut out by the wall rule)


def tunnel_overhead(roads, index, ri, dw=None):
    """Per point of tunnel road ri: height from its surface up to the lowest other carriageway over it
    (more than 1 m above; inf: none). index: SegmentIndex with bridges."""
    r = roads[ri]
    n = len(r.pts)
    out = np.full(n, np.inf)
    dw = _drawn_all(roads) if dw is None else dw
    lo, hi = r.pts.min(axis=0) - r.hw - 3, r.pts.max(axis=0) + r.hw + 3
    pairs = [(oj, si) for oj, si in index.near(lo[0], lo[1], hi[0], hi[1])
             if oj != ri and oj not in r.linked and roads[oj].z is not None and not roads[oj].tunnel
             and dw[oj][si] and dw[oj][si + 1]]
    if not pairs:
        return out
    segs = _Segs(roads, pairs)
    d = r.dirs()
    left = np.column_stack([-d[:, 1], d[:, 0]])
    fl = r.flare if r.flare is not None and len(r.flare) == n else np.zeros(n)
    half = r.hw + 0.9 + fl                 # (the tube: carriageway + walkway, tunnels.WALK)
    for u in (-1.0, -0.5, 0.0, 0.5, 1.0):  # (across the whole tube, as tunnels._headroom)
        q = r.pts + left * (u * half)[:, None]
        t, dist, off = _project_many(q, segs.a, segs.b)
        on = dist < segs.half_width(t)
        for i, k in zip(*np.nonzero(on)):
            oj, si = pairs[k]
            zo = float(roads[oj].surface_z(si, t[i, k], off[i, k]))
            h = zo - r.z[i]
            if h > 1.0:
                out[i] = min(out[i], h)
    return out


def tunnel_nodes(roads, tol=0.25):
    """Where tunnels meet underground they get one height. Each street through a tunnel is smoothed on its own
    and has no ground to hold it: at the junction under Bern's Schanzenstrasse four pieces met at four heights,
    one of them 28 m too high. The heights at the portals (ends shared with a road in the open) are kept, the
    nodes between follow from them (weighted by length, like a hanging net). Returns the pieces changed."""
    T = [k for k, r in enumerate(roads) if r.tunnel and r.z is not None and len(r.pts) > 2]
    if len(T) < 2:
        return 0
    key = lambda p: (int(round(p[0] * 2)), int(round(p[1] * 2)))  # noqa: E731
    at = defaultdict(list)                       # node -> [(piece, end)]
    for k in T:
        for e in (0, -1):
            at[key(roads[k].pts[e])].append((k, e))
    fixed = {}
    for o in roads:
        if not o.tunnel and o.z is not None and len(o.pts) > 1:
            for e in (0, -1):
                n = key(o.pts[e])
                if n in at and (n not in fixed or o.rank > fixed[n][0]):
                    fixed[n] = (o.rank, float(o.z[e]))
    h = {n: fixed[n][1] if n in fixed else float(np.median([roads[k].z[e] for k, e in v])) for n, v in at.items()}
    broken = {n for n, v in at.items() if len(v) > 1 and np.ptp([roads[k].z[e] for k, e in v]) > tol}
    if not broken:
        return 0
    # the connected tunnels around a broken node
    todo, comp = list(broken), set(broken)
    while todo:
        for k, _ in at[todo.pop()]:
            for e in (0, -1):
                n = key(roads[k].pts[e])
                if n not in comp:
                    comp.add(n)
                    if n not in fixed:
                        todo.append(n)
    length = {k: float(np.sum(np.linalg.norm(np.diff(roads[k].pts, axis=0), axis=1))) for k in T}
    free = [n for n in comp if n not in fixed and len(at[n]) > 1]
    if any(n in fixed for n in comp):
        for _ in range(400):
            for n in free:
                nb = [(h[key(roads[k].pts[-1 if e == 0 else 0])], 1.0 / max(length[k], 1.0)) for k, e in at[n]
                      if (m := key(roads[k].pts[-1 if e == 0 else 0])) != n and (m in fixed or len(at[m]) > 1)]
                if nb:
                    h[n] = sum(z * w for z, w in nb) / sum(w for _, w in nb)
    count = 0
    for k in {k for n in comp for k, _ in at[n]}:
        r = roads[k]
        a, b = key(r.pts[0]), key(r.pts[-1])
        za, zb = (h[a] if a in comp else r.z[0]), (h[b] if b in comp else r.z[-1])
        if abs(za - r.z[0]) < 0.02 and abs(zb - r.z[-1]) < 0.02:
            continue
        f = np.linspace(0.0, 1.0, len(r.z))
        own = r.z - (r.z[0] + (r.z[-1] - r.z[0]) * f)         # its shape over the chord, unless that ran away
        r.z = za + (zb - za) * f + np.clip(own, -0.02 * length[k], 0.02 * length[k])
        count += 1
    return count


def tunnel_clearance(roads, index):
    """Lower every tunnel run whose road lies less than TUNNEL_COVER under a street crossing over it:
    a smooth dip (CLEAR_GRADE mean grade, never steeper than CLEAR_GRADE_MAX) between its portals (the
    run's ends stay where they are). The street above is never moved. Returns (tunnels lowered, max
    drop, points that could not go low enough)."""
    dw = _drawn_all(roads)
    done = set()
    lowered, top, short = 0, 0.0, 0
    smooth = lambda f: f * f * (3 - 2 * f)  # noqa: E731
    for ti, Tn in enumerate(roads):
        if ti in done or not Tn.tunnel or Tn.z is None or len(Tn.pts) < 2:
            continue
        parts, s = _chain_view(roads, ti)
        tu = np.concatenate([np.full(len(o), roads[rj].tunnel) for rj, o in parts])
        piece = np.concatenate([np.full(len(o), rj) for rj, o in parts])
        mine = np.flatnonzero(piece == ti)
        a, b = mine[0], mine[-1]
        while a > 0 and tu[a - 1]:
            a -= 1
        while b < len(tu) - 1 and tu[b + 1]:
            b += 1
        run = np.arange(a, b + 1)
        members = set(int(k) for k in piece[run])
        done |= members
        need = np.full(len(s), np.nan)
        at = 0
        for rj, o in parts:
            if rj in members and roads[rj].z is not None:
                need[at:at + len(o)] = TUNNEL_COVER - tunnel_overhead(roads, index, rj, dw)[o]
            at += len(o)
        req = run[np.isfinite(need[run]) & (need[run] > 0.02)]
        if not len(req):
            continue
        sa, sb = s[a], s[b]
        drop = np.zeros(len(s))
        for k in req:
            left_room = s[k] - sa - CLEAR_PLATEAU
            right_room = sb - s[k] - CLEAR_PLATEAU
            room = min(left_room, right_room)
            n_ok = min(need[k], max(0.0, room) * CLEAR_GRADE_MAX / 1.5)
            if need[k] - n_ok > 0.05:
                short += 1
            if n_ok <= 0.0:
                continue
            fl = min(n_ok / CLEAR_GRADE, max(left_room, 1e-3))
            fr = min(n_ok / CLEAR_GRADE, max(right_room, 1e-3))
            ds = s[run] - s[k]
            f = np.where(ds < 0, 1.0 - (-ds - CLEAR_PLATEAU) / fl, 1.0 - (ds - CLEAR_PLATEAU) / fr)
            drop[run] = np.maximum(drop[run], n_ok * smooth(np.clip(f, 0.0, 1.0)))
        if not drop.any():
            continue
        at = 0
        for rj, o in parts:
            if rj in members and roads[rj].z is not None:
                roads[rj].z[o] = roads[rj].z[o] - drop[at:at + len(o)]
            at += len(o)
        lowered += 1
        top = max(top, float(drop.max()))
    return lowered, top, short


def tunnel_forks(roads):
    """Tubes that fork or merge underground share one floor until they lie clear of each other: the less
    important one takes the other's surface as long as the lanes overlap, then runs on to its own height.
    (Each was lowered under the streets above on its own: at both forks of the Kleine Westtangente in Bern a
    road surface stood 1-2 m high across the other tube's lane.) Returns the pieces changed."""
    T = [k for k, r in enumerate(roads) if r.tunnel and r.z is not None and len(r.pts) > 3
         and (r.keep is None or r.keep.any())]
    ends = {k: roads[k].pts[[0, -1]] for k in T}
    meet = lambda p, k: np.hypot(*(ends[k] - p).T).min() < 0.7  # noqa: E731
    count = 0
    done = []
    for k in sorted(T, key=lambda k: _key(roads, k), reverse=True):
        r = roads[k]
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(r.pts, axis=0), axis=1))]
        off = []
        for e in (0, len(s) - 1):
            own = [j for j in done if j not in r.linked and meet(r.pts[e], j)]
            order = np.arange(len(s)) if e == 0 else np.arange(len(s))[::-1]
            c, last = np.zeros(len(s)), None
            if own:
                gap, zo = np.full(len(s), np.inf), np.zeros(len(s))
                for j in own:
                    o = roads[j]
                    t, dist, side = _project_many(r.pts, o.pts[:-1], o.pts[1:])
                    q = dist.argmin(axis=1)
                    n = np.arange(len(s))
                    d = dist[n, q] - FORK_NEAR * (o.hw + r.hw)
                    z = np.array([float(o.surface_z(int(a), t[i, a], 0.0)) for i, a in enumerate(q)])
                    # (behind its end the other tube says nothing: the wide piece going the other way won there)
                    d[(dist[n, q] > 0.5) & (((q == 0) & (t[n, q] <= 0)) | ((q == len(o.pts) - 2) & (t[n, q] >= 1)))] = np.inf
                    b = d < gap
                    gap[b], zo[b] = d[b], z[b]
                for i in order:
                    if gap[i] > 0:
                        break
                    c[i], last = zo[i] - r.z[i], i
            held = any(j != k and j in r.linked and meet(r.pts[e], j) for j in T)
            if last is None or (held and abs(c[e]) > 0.05):      # (its own street goes on here at another height)
                off.append((np.zeros(len(s)), None))
                continue
            off.append((c, last))
        (a, ia), (b, ib) = off
        both = a + b
        ia, ib = -1 if ia is None else ia, len(s) if ib is None else ib
        if ib <= ia:                       # (side by side all the way)
            both = np.where(np.arange(len(s)) <= ia, a, b)
        else:
            sa, sb = (s[ia] if ia >= 0 else 0.0), (s[ib] if ib < len(s) else s[-1])
            for i in range(ia + 1, ib):    # between the forks: each correction fades out on its own
                for at, v in ((sa, a[ia] if ia >= 0 else 0.0), (sb, b[ib] if ib < len(s) else 0.0)):
                    f = min(abs(s[i] - at) / min(max(abs(v) * 1.5 / FORK_GRADE, 6.0), max(sb - sa, 1e-3)), 1.0)
                    both[i] += v * (1 - f * f * (3 - 2 * f))
        if np.abs(both).max() > 0.02:
            r.z = r.z + both
            count += 1
        done.append(k)
    return count


FORK_START = 0.06   # m: ... such a cut begins where they are this far apart (it was 15 cm, across the lane)
FORK_LEVEL = 0.2    # m of height between two tubes from which their carriageways end at the line between them
FORK_NEAR = 0.6     # share of the two half widths up to which tubes at a fork share one floor. Further on
FORK_GRADE = 0.10   # level_cuts parts the carriageways (sharing it longer lifted the tubes into the street above)


def deck_groups(roads, index):
    """Decks that touch or overlap another carriageway at about their level (ramps merging into a
    flyover, one-way decks side by side, a deck beside a street at its foot) are one surface: where
    the carriageways meet, the less important one takes the other's surface (its centre on it) or the
    other's edge height (edges touching), eased in along its street. Without this the decks of the
    Hardbruecke ramps stood 12-50 cm apart side by side. index: SegmentIndex with bridges. At least
    one road of every pair is a bridge (ground roads among themselves: _touch_pin / _overlap_pin).
    Returns the roads changed."""
    dw = _drawn_all(roads)
    changed = 0
    order = sorted(range(len(roads)), key=lambda k: _key(roads, k), reverse=True)
    for ri in order:
        r = roads[ri]
        if r.z is None or r.tunnel or r.ring or len(r.pts) < 3 or not dw[ri].any():
            continue
        me = _key(roads, ri)
        n = len(r.pts)
        lo, hi = r.pts.min(axis=0), r.pts.max(axis=0)
        reach = r.hw + 8.0
        pairs = [(oj, si) for oj, si in index.near(lo[0] - reach, lo[1] - reach, hi[0] + reach, hi[1] + reach)
                 if oj != ri and oj not in r.linked and roads[oj].z is not None and not roads[oj].tunnel
                 and (r.bridge or roads[oj].bridge) and _key(roads, oj) > me and dw[oj][si] and dw[oj][si + 1]]
        if not pairs:
            continue
        segs = _Segs(roads, pairs)
        t, dist, off = _project_many(r.pts, segs.a, segs.b)
        ohw = segs.half_width(t)
        fl = r.flare if r.flare is not None and len(r.flare) == n else np.zeros(n)
        gap = dist - ohw - (r.hw + fl)[:, None]
        # only side by side / merging (a road crossing a deck is a grade separation: deck_clearance)
        sd = segs.b - segs.a
        sd = sd / np.maximum(np.linalg.norm(sd, axis=1, keepdims=True), 1e-9)
        par = np.abs(r.dirs() @ sd.T)
        cand = (gap < TOUCH) & (par >= LEVEL_PARALLEL)
        if not cand.any():
            continue
        cam = 0.0 if r.oneway else CAMBER
        target = np.full(n, np.nan)
        for i in np.flatnonzero(cand.any(axis=1) & dw[ri]):
            ks = np.flatnonzero(cand[i])
            k = ks[np.argmin(dist[i, ks])]
            oj, si = pairs[k]
            o = roads[oj]
            if dist[i, k] < ohw[i, k]:          # centre on the other deck: its surface
                zt = float(o.surface_z(si, t[i, k], off[i, k]))
            else:                               # edges touching: its edge height, our camber on top
                zt = float(o.surface_z(si, t[i, k], np.sign(off[i, k]) * ohw[i, k])) + cam * r.hw
            if abs(zt - r.z[i]) < LEVEL_MIN:
                target[i] = zt
        pinned = r.pinned if r.pinned is not None and len(r.pinned) == n else np.zeros(n, bool)
        anchors = np.isfinite(target) & ~pinned
        if anchors.sum() < 2:                    # (a lone point is sampling noise)
            continue
        need = np.where(anchors, target - r.z, 0.0)
        if np.abs(need).max() < 0.02:
            continue
        _blend_in(roads, ri, anchors, need)
        r.pinned = anchors | pinned
        changed += 1
    return changed


SIDE_NEAR = 1.0     # m: carriageways side by side with less than this between their edges ...
SIDE_STEP = 0.12    # ... and this much height between those edges have a step between two lanes


def _side_gaps(roads, index, dw, ri, cut=False, above=None):
    """Both edges of road ri against the carriageways running along beside them: (dz, other), each (n, 2) for
    the right / left edge: height of the other road's surface over ours there (NaN: none beside), and which."""
    r = roads[ri]
    n = len(r.pts)
    dz, who, best = np.full((n, 2), np.nan), np.full((n, 2), -1), np.full((n, 2), -np.inf)
    sel = np.flatnonzero(dw[ri])
    hwp = r.hw + (r.flare if r.flare is not None and len(r.flare) == n else np.zeros(n))
    for w0 in range(0, len(sel), 128):
        q = sel[w0:w0 + 128]
        offs = np.column_stack([-hwp[q], hwp[q]])
        if cut and r.cut is not None:
            offs = np.clip(offs, r.cut[q, 0][:, None], r.cut[q, 1][:, None])
        _, rows, oj, marg, zo, par = _level_samples(roads, index, dw, ri, q, offs, near=SIDE_NEAR, cut=cut)
        if not len(rows):
            continue
        d = zo - r.cross_z(q, offs).ravel()[rows]
        ok = (par >= LEVEL_PARALLEL) & (np.abs(d) < CLEAR)
        if above is not None:
            ok &= np.array([above(k) for k in oj], bool)
        for k in np.flatnonzero(ok):
            i, c = q[rows[k] // 2], rows[k] % 2
            if marg[k] > best[i, c]:
                best[i, c], dz[i, c], who[i, c] = marg[k], d[k], oj[k]
    return dz, who


def _walled(roads, index, dw, long=None):
    """{road: (n, 2) bool}: edges (right, left) where the step to the carriageway beside belongs to a stretch
    that reaches LEVEL_MIN somewhere: a wall parts the two from where the step starts. Stretches are followed
    across the pieces of a street and both of its sides (edge points within 2 m of each other). long: also those
    this many points long that level_sides could not level (both lanes held by other roads)."""
    runs, cells = [], defaultdict(list)
    for ri, r in enumerate(roads):
        if r.z is None or r.tunnel or len(r.pts) < 2 or not dw[ri].any():
            continue
        dz, _ = _side_gaps(roads, index, dw, ri)
        d = r.dirs()
        left = np.column_stack([-d[:, 1], d[:, 0]])
        for c in (0, 1):
            for run in _runs(np.isfinite(dz[:, c]) & (np.abs(dz[:, c]) >= SIDE_STEP)):
                k = len(runs)
                runs.append((ri, c, run, float(np.abs(dz[run, c]).max())))
                e = r.pts[run] + left[run] * (r.hw if c else -r.hw)
                for q in {tuple(v) for v in np.floor(e / 2.0).astype(int)}:
                    cells[q].append(k)
    top = list(range(len(runs)))

    def find(k):
        while top[k] != k:
            top[k] = top[top[k]]
            k = top[k]
        return k
    for (x, y), ks in cells.items():
        for q in ((0, 0), (1, 0), (0, 1), (1, 1), (1, -1)):
            for j in cells.get((x + q[0], y + q[1]), ()):
                top[find(ks[0])] = find(j)
        for j in ks[1:]:
            top[find(ks[0])] = find(j)
    high = defaultdict(float)
    for k, q in enumerate(runs):
        reach = long is not None and q[2].stop - q[2].start >= long
        high[find(k)] = max(high[find(k)], LEVEL_MIN if reach else q[3])
    out = {}
    for k, (ri, c, run, _) in enumerate(runs):
        if high[find(k)] >= LEVEL_MIN:
            out.setdefault(ri, np.zeros((len(roads[ri].pts), 2), bool))[run, c] = True
    return out


def _one_ramp(a, b) -> bool:
    """Two service ways that meet at an end and run side by side: the lanes of one ramp or yard, one surface."""
    if a.priority > 3 or b.priority > 3:
        return False
    A, B = a.pts[[0, -1]], b.pts[[0, -1]]
    return bool(np.linalg.norm(A[:, None] - B[None], axis=-1).min() < 1.0)


def level_sides(roads, index, log=print):
    """Two carriageways side by side without room for a wall between them are either level or parted by a wall.
    The two directions of a street come from two profiles: where they lay 12 cm to 1 m apart the drawn roads met
    in a step (or a slope of asphalt) in the middle of the street. The less important one takes the height of the
    other along the whole stretch; stretches that reach LEVEL_MIN somewhere (a ramp climbing away) are
    left to level_cuts, whose wall starts where the step does. Returns the roads changed."""
    dw = _drawn_all(roads)
    walled = _walled(roads, index, dw)
    changed = 0
    for ri in sorted(range(len(roads)), key=lambda k: _key(roads, k), reverse=True):
        r = roads[ri]
        if r.z is None or r.tunnel or r.ring or len(r.pts) < 3 or not dw[ri].any():
            continue
        me = _key(roads, ri)
        dz, who = _side_gaps(roads, index, dw, ri, above=lambda k: _key(roads, k) > me)
        need, anchors = np.zeros(len(r.pts)), np.zeros(len(r.pts), bool)
        if ri in walled:                # (no wall between the two lanes of a ramp: Basel, a garage)
            same = np.isin(who, [k for k in np.unique(who) if k >= 0 and _one_ramp(r, roads[k])])
            dz[walled[ri] & ~same] = np.nan
        for c in (0, 1):
            for run in _runs(np.isfinite(dz[:, c])):
                v = np.abs(dz[run, c])
                if v.max() >= LEVEL_MIN or v.max() < SIDE_STEP or run.stop - run.start < 3:
                    continue
                m = np.arange(run.start, run.stop)
                m = m[~anchors[m] | (np.abs(dz[m, c]) < np.abs(need[m]))]
                need[m], anchors[m] = dz[m, c], True
        if not anchors.any():
            continue
        _blend_in(roads, ri, anchors, need)
        r.pinned = anchors if r.pinned is None else (r.pinned | anchors)
        r.beside = anchors if r.beside is None or len(r.beside) != len(anchors) else (r.beside | anchors)
        changed += 1
    return changed


LINK_SHORT = 30         # points: a street this short between two others
LINK_OFF = 0.12         # m its profile may miss the surface of the street it ends on
LINK_GRADE = 0.22       # steepest grade it may get for lying on both


def lay_links(roads, index) -> int:
    """A short steep street between two others ends on both carriageways: its profile was one straight ramp from
    centre line to centre line, 30 cm below the upper street already at that street's edge (Basel). It
    lies on each street up to its edge and climbs in between. Returns the streets changed."""
    n = 0
    for ri, r in enumerate(roads):
        if r.z is None or r.bridge or r.tunnel or r.ring or r.on_route or not 6 <= len(r.pts) <= LINK_SHORT or len(r.chain or ()) > 1:
            continue
        own = owner_surface(roads, index, ri, r.pts, dip=False)
        on = np.isfinite(own) & (np.abs(own - r.z) < WARP_MAX)
        if not (on[0] and on[-1]) or on.all():
            continue
        a, b = int(np.argmin(on)) - 1, len(on) - int(np.argmin(on[::-1]))     # last point on either street
        if on[a + 1:b].any() or b - a < 4 or max(np.abs(own - r.z)[on]) < LINK_OFF:
            continue
        g = (own[b] - own[a]) / (b - a)
        if abs(g) * 1.2 / STEP > LINK_GRADE:
            continue
        u = np.arange(b - a + 1) / (b - a)
        ends = 0.6 * g * (b - a)
        z = (own[a] * (2 * u**3 - 3 * u**2 + 1) + own[b] * (3 * u**2 - 2 * u**3) + ends * (2 * u**3 - 3 * u**2 + u))
        r.z = np.concatenate([own[:a], z, own[b + 1:]])
        n += 1
    return n


def settle_sides(roads, index, log=print, rounds=4):
    """level_sides until nothing is left to do: the streets joining a street that moved follow it, then every
    street is made smooth again (which may move an edge a little: the next round). Run before level_cuts."""
    every = index.with_bridges() if hasattr(index, "with_bridges") else SegmentIndex(roads, bridges=True)
    before = side_steps(roads, every)
    n = 0
    for _ in range(rounds):
        k = level_sides(roads, every, log)
        if not k:
            break
        n += k
        _overlap_pin(roads, index)
        ease_breaks(roads, index=every)
    k = lay_links(roads, index)
    if k:
        log(f"Roads: {k} short links laid onto the streets at both ends")
    if n:
        log(f"Roads: steps between lanes side by side on {STEP * sum(q[5] for q in before) / 2:.0f} m levelled or left to a wall")
    return n


def side_steps(roads, index=None):
    """Points where two carriageways lie side by side with a step of SIDE_STEP to LEVEL_MIN between them and no
    wall (both as drawn, level cuts included): [(x, y, step, road, other)], strongest first."""
    index = index or SegmentIndex(roads, bridges=True)
    dw = _drawn_all(roads)
    out = []
    for ri, r in enumerate(roads):
        if r.z is None or r.tunnel or len(r.pts) < 3 or not dw[ri].any():
            continue
        dz, who = _side_gaps(roads, index, dw, ri, cut=True)
        walled = np.zeros_like(who, bool) if r.cut is None else np.isfinite(r.cut)
        d = r.dirs()
        left = np.column_stack([-d[:, 1], d[:, 0]])
        for c in (0, 1):
            for run in _runs(np.isfinite(dz[:, c]) & (np.abs(dz[:, c]) >= SIDE_STEP) & ~walled[:, c]):
                if run.stop - run.start < 3:
                    continue
                i = run.start + int(np.abs(dz[run, c]).argmax())
                p = r.pts[i] + left[i] * (r.hw if c else -r.hw)
                out.append((float(p[0]), float(p[1]), float(abs(dz[i, c])), ri, int(who[i, c]), run.stop - run.start))
    return sorted(out, key=lambda q: -q[2])


def level_cuts(roads, log=print):
    """Two roads side by side (or overlapping in plan) at levels LEVEL_MIN or more apart, where neither
    is laid onto the other (roads.section only lays within WARP_MAX) and no deck stands CLEAR above the
    other: both ribbons end at one line in the middle between their edges and the lower road gets a
    retaining wall there (level_walls). Before, both were drawn whole and the upper one's edge stood as a
    1.45 m cliff inside the lower carriageway (Bern Eigerstrasse, Basel Viaduktstrasse). Ramps of a
    flyover lying beside or over the street below are the same case. Crossings (not side by side) are
    left alone: under a bridge deck_clearance gives them headroom. Sets Road.cut / cut_other / cut_low.
    Run after the final profiles (repair_profiles) and widths (island_room). Returns metres cut."""
    open_air, below = SegmentIndex(roads, bridges=True), None
    dw = _drawn_all(roads)
    u = np.linspace(-1.0, 1.0, LEVEL_K)
    walled = _walled(roads, open_air, dw, long=8)
    total, n_roads = 0, 0
    for ri, r in enumerate(roads):
        r.cut = r.cut_other = r.cut_low = None
        if r.z is None or len(r.pts) < 2 or not dw[ri].any():
            continue
        index = open_air
        if r.tunnel:                    # (tubes among themselves, at a fork underground)
            index = below = below or SegmentIndex(roads, bridges=True, tunnels=True)
        n = len(r.pts)
        lim = np.column_stack([np.full(n, -np.inf), np.full(n, np.inf)])
        other = np.full((n, 2), -1)
        low = np.zeros((n, 2), bool)
        apart = np.zeros(n)
        hwp = r.hw + (r.flare if r.flare is not None and len(r.flare) == n else np.zeros(n))
        pidx = np.flatnonzero(dw[ri])
        for w0 in range(0, len(pidx), 48):
            sel = pidx[w0:w0 + 48]
            offs = u[None, :] * hwp[sel, None]
            _, rows, oj, marg, zo, par = _level_samples(roads, index, dw, ri, sel, offs, near=LEVEL_NEAR)
            if not len(rows):
                continue
            zx = r.cross_z(sel, offs).ravel()[rows]
            dz = zo - zx
            up_bridge = np.where(dz > 0, np.array([roads[k].bridge for k in oj], bool), r.bridge)
            head = np.abs(dz) - np.where(up_bridge, DECK, 0.0)
            least = np.full(len(dz), FORK_START if r.tunnel else LEVEL_MIN)
            if ri in walled:            # (the wall starts where the step does)
                least[walled[ri][sel[rows // LEVEL_K], (rows % LEVEL_K >= LEVEL_K // 2).astype(int)]] = SIDE_STEP
            q = (np.abs(dz) >= least) & (par >= LEVEL_PARALLEL) & (~up_bridge | (head < CLEAR))
            if not q.any():
                continue
            np.maximum.at(apart, sel[rows[q] // LEVEL_K], np.abs(dz[q]))
            M = len(sel) * LEVEL_K
            blocked = np.zeros(M, bool)
            bm, bo, bl = np.full(M, -np.inf), np.full(M, -1), np.zeros(M, bool)
            rq, order = rows[q], np.argsort(marg[q])     # per sample the road reaching furthest over it
            blocked[rq] = True
            bm[rq[order]] = marg[q][order]
            bo[rq[order]] = oj[q][order]
            bl[rq[order]] = (dz[q] > 0)[order]
            blocked, bm, bo, bl = (v.reshape(len(sel), LEVEL_K) for v in (blocked, bm, bo, bl))
            for a_, i in enumerate(sel):
                row = blocked[a_]
                if not row.any() or row.all():
                    continue            # covered from edge to edge: stacked, not side by side
                for col, e, step, sg in ((1, LEVEL_K - 1, -1, 1.0), (0, 0, 1, -1.0)):
                    if not row[e]:
                        continue
                    k = e
                    while 0 <= k + step < LEVEL_K and row[k + step]:
                        k += step
                    edge_o = offs[a_, k] - sg * bm[a_, k]
                    # (bm is measured to the other carriageway: its edge lies bm further in)
                    c = 0.5 * (edge_o + sg * hwp[i])
                    if col:
                        lim[i, 1] = min(lim[i, 1], c)
                    else:
                        lim[i, 0] = max(lim[i, 0], c)
                    other[i, col] = bo[a_, e]
                    low[i, col] = bl[a_, e]
        if not np.isfinite(lim).any():
            continue
        for col in (0, 1):
            act = np.isfinite(lim[:, col])
            for run in _runs(act):
                # a lone point is sampling noise; tubes that stay (nearly) level need no cut
                if run.stop - run.start < 2 or (r.tunnel and apart[run].max() < FORK_LEVEL):
                    lim[run, col] = np.inf if col else -np.inf
                    other[run, col] = -1
                    continue
                v = lim[run, col]
                lim[run, col] = [np.median(v[max(0, k - 2):k + 3]) for k in range(len(v))]
        narrow = (lim[:, 1] - lim[:, 0]) < LEVEL_KEEP
        lim[narrow] = (-np.inf, np.inf)
        other[narrow] = -1
        if not np.isfinite(lim).any():
            continue
        r.cut, r.cut_other, r.cut_low = lim, other, low & (other >= 0)
        n_roads += 1
        total += int(np.isfinite(lim).any(axis=1).sum())
    total += _match_tube_cuts(roads)
    if total:
        log(f"Roads: {n_roads} roads beside another at a different level, {total * STEP:.0f} m cut at the "
            f"line between them (retaining walls)")
    return total * STEP


def _match_tube_cuts(roads):
    """Where one tube ends at the line between two (level_cuts), the other one ends there too. At a fork the
    upper lane went on for some metres over the lower one that was already cut: a 15 cm step across the lane
    (Bern, Kleine Westtangente). Returns the points cut."""
    n_new = 0
    for ai, a in enumerate(roads):
        if not a.tunnel or a.cut is None:
            continue
        d = a.dirs()
        left = np.column_stack([-d[:, 1], d[:, 0]])
        for col in (0, 1):
            for bi in np.unique(a.cut_other[:, col]):
                if bi < 0 or not roads[bi].tunnel:
                    continue
                b = roads[bi]
                i = np.flatnonzero((a.cut_other[:, col] == bi) & np.isfinite(a.cut[:, col]))
                q = a.pts[i] + left[i] * a.cut[i, col][:, None]
                t, dist, off = _project_many(b.pts, q[:-1], q[1:]) if len(i) > 1 else (None, None, None)
                if t is None:
                    continue
                m, k = np.arange(len(b.pts)), dist.argmin(axis=1)
                gap = np.linalg.norm(q[k + 1] - q[k], axis=1) > 3.0        # (two separate stretches)
                inner = (t[m, k] > 0) & (t[m, k] < 1) & ~gap & (dist[m, k] < b.hw + 0.5)
                foot = q[k] + np.clip(t[m, k], 0, 1)[:, None] * (q[k + 1] - q[k])
                db = b.dirs()
                o = ((foot - b.pts) * np.column_stack([-db[:, 1], db[:, 0]])).sum(axis=1)
                if b.cut is None:
                    nb = len(b.pts)
                    b.cut = np.column_stack([np.full(nb, -np.inf), np.full(nb, np.inf)])
                    b.cut_other, b.cut_low = np.full((nb, 2), -1), np.zeros((nb, 2), bool)
                for j in np.flatnonzero(inner & (np.abs(o) > 0.5)):
                    c = 1 if o[j] > 0 else 0
                    if np.isfinite(b.cut[j, c]) or abs(o[j] - (b.cut[j, 1 - c] if np.isfinite(b.cut[j, 1 - c]) else -np.sign(o[j]) * b.hw)) < LEVEL_KEEP:
                        continue
                    b.cut[j, c], b.cut_other[j, c] = o[j], ai
                    b.cut_low[j, c] = not a.cut_low[i[k[j]], col]
                    n_new += 1
    return n_new


def _surface_at_pts(o, q):
    """Surface height of road o at points q (n, 2) (its nearest segment, offsets clamped at its edge)."""
    t, dist, off = _project_many(q, o.pts[:-1], o.pts[1:])
    si = dist.argmin(axis=1)
    rr = np.arange(len(q))
    return np.array([o.surface_z(s_, t_, f_) for s_, t_, f_ in zip(si, t[rr, si], off[rr, si])], float)


def _level_lines(roads):
    """The retaining walls of the level cuts as lines: (points, direction to the upper road, height of the
    lower carriageway, height of the upper one, upper one is a deck). The lower road brings its wall; where it
    has none (three streets meet at a node: 6 m of open step in Basel) the upper road closes the gap."""
    lines, P0, P1 = [], [], []
    for lower in (True, False):
        for r in roads:
            if r.cut is None or r.cut_low is None or r.z is None or (r.tunnel and not lower):
                continue
            d = r.dirs()
            left = np.column_stack([-d[:, 1], d[:, 0]])
            for col, sg in ((1, 1.0), (0, -1.0)):
                act = np.isfinite(r.cut[:, col]) & (r.cut_low[:, col] == lower) & (r.cut_other[:, col] >= 0)
                for run in _runs(act):
                    idx = np.arange(run.start, run.stop)
                    if len(idx) < 2:
                        continue
                    c = r.cut[idx, col]
                    q = r.pts[idx] + left[idx] * c[:, None]
                    own = r.cross_z(idx, c[:, None])[:, 0]
                    far = np.empty(len(idx))
                    for oj in np.unique(r.cut_other[idx, col]):
                        m = r.cut_other[idx, col] == oj
                        far[m] = _surface_at_pts(roads[oj], q[m])
                    if lower:
                        upb = np.array([roads[o].bridge for o in r.cut_other[idx, col]], bool)
                        lines.append((q, sg * left[idx], own, far, upb))
                        P0.append(q[:-1])
                        P1.append(q[1:])
                        continue
                    open_ = own - far > LOW_WALL
                    if P0 and open_.any():
                        a, b = np.concatenate(P0), np.concatenate(P1)
                        ab = b - a
                        ap = q[:, None] - a[None]
                        u = np.clip((ap * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-9), 0.0, 1.0)
                        open_ &= np.linalg.norm(ap - u[..., None] * ab, axis=-1).min(axis=1) > WALL_GAP
                    wide = np.convolve(open_, np.ones(5), "same") > 0 if len(open_) >= 5 else open_
                    for g in _runs(wide):
                        if g.stop - g.start >= 3:
                            lines.append((q[g], -sg * left[idx][g], far[g], own[g], np.full(g.stop - g.start, r.bridge)))
    return lines


def level_walls(roads) -> Mesh:
    """Concrete retaining walls on the level cuts (level_cuts): from just under the lower road up to
    the upper road's surface, with a parapet on top (a bridge deck: up to the deck, its parapet stands
    on the deck edge, see bridge_structures)."""
    mesh = Mesh()
    for q, out, zlow, ztop, upb in _level_lines(roads):
        bot = zlow - 0.3
        # (a parapet of 35 cm on a step of 20 cm was a lone block between two lanes)
        rise = smooth_1d(np.maximum(ztop - zlow, 0.0), 3.0)
        para = PARAPET[1] * np.clip((rise - LOW_WALL) / 0.4, 0.0, 1.0)
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
        n = len(q)
        head = ztop + np.where(upb, -0.02, para)
        for k in range(n - 1):
            if np.linalg.norm(q[k + 1] - q[k]) < 0.05:
                continue
            u0, u1 = s[k] / 2.5, s[k + 1] / 2.5
            f0, f1 = q[k] - out[k] * 0.03, q[k + 1] - out[k + 1] * 0.03
            t0, t1 = head[k], head[k + 1]
            n_in = np.r_[-(out[k] + out[k + 1]) / 2, 0.0]
            _face(mesh, "irl_concrete", [(*f0, bot[k]), (*f1, bot[k + 1]), (*f1, t1), (*f0, t0)], n_in,
                  [(u0, bot[k] / 2.5), (u1, bot[k + 1] / 2.5), (u1, t1 / 2.5), (u0, t0 / 2.5)])
            if upb[k] and upb[k + 1]:
                # parapet + railing on the deck's cut edge (bridge_structures leaves that side out)
                t0, t1 = ztop[k] + PARAPET[1], ztop[k + 1] + PARAPET[1]
            b0, b1 = q[k] + out[k] * LEVEL_WALL, q[k + 1] + out[k + 1] * LEVEL_WALL
            _face(mesh, "irl_concrete", [(*f0, t0), (*f1, t1), (*b1, t1), (*b0, t0)], (0, 0, 1),
                  [(u0, 0), (u1, 0), (u1, 0.1), (u0, 0.1)])
            _face(mesh, "irl_concrete", [(*b0, ztop[k] - 0.05), (*b1, ztop[k + 1] - 0.05), (*b1, t1), (*b0, t0)],
                  np.r_[(out[k] + out[k + 1]) / 2, 0.0], [(u0, 0), (u1, 0), (u1, 0.15), (u0, 0.15)])
            for e, f, b, t in ((k, f0, b0, t0),) * (k == 0) + ((k + 1, f1, b1, t1),) * (k == n - 2):
                along = (q[1] - q[0]) * -1.0 if e == 0 else q[-1] - q[-2]      # (closed at both ends)
                _face(mesh, "irl_concrete", [(*f, bot[e]), (*b, bot[e]), (*b, t), (*f, t)], np.r_[along, 0.0],
                      [(0, bot[e] / 2.5), (0.11, bot[e] / 2.5), (0.11, t / 2.5), (0, t / 2.5)])
            if upb[k] and upb[k + 1]:
                rp0, rp1 = q[k] + out[k] * 0.12, q[k + 1] + out[k + 1] * 0.12
                rq_ = [(*rp0, t0), (*rp1, t1), (*rp1, t1 + RAIL), (*rp0, t0 + RAIL)]
                for w_ in (n_in, -n_in):
                    _face(mesh, "irl_d_railing", rq_, w_, [(s[k], 0), (s[k + 1], 0), (s[k + 1], 1), (s[k], 1)])
    return mesh


def off_level_walls(mesh, roads) -> int:
    """Paving that reaches through a level wall from the upper road down to the lower one is taken out: both
    carriageways end at the wall, the sheet between them stuck out of it on both sides. Returns the triangles."""
    A, B, low = [], [], []
    for r in roads:
        if r.cut is None or r.cut_low is None or r.z is None:
            continue
        d = r.dirs()
        left = np.column_stack([-d[:, 1], d[:, 0]])
        for col in (1, 0):
            for run in _runs(np.isfinite(r.cut[:, col]) & r.cut_low[:, col] & (r.cut_other[:, col] >= 0)):
                idx = np.arange(run.start, run.stop)
                c = r.cut[idx, col]
                q = r.pts[idx] + left[idx] * c[:, None]
                zl = r.cross_z(idx, c[:, None])[:, 0]
                zu = np.array([_surface_at_pts(roads[o], q[k:k + 1])[0] for k, o in enumerate(r.cut_other[idx, col])])
                for k in range(len(idx) - 1):
                    if min(zu[k] - zl[k], zu[k + 1] - zl[k + 1]) > 0.15:
                        A.append(q[k])
                        B.append(q[k + 1])
                        low.append((min(zl[k], zl[k + 1]), max(zu[k], zu[k + 1])))
    if not A:
        return 0
    A, B, low = np.array(A), np.array(B), np.array(low)
    cross = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    gone = 0
    for part in mesh.parts.values():
        if not len(part.indices):
            continue
        I = np.asarray(part.indices, int).reshape(-1, 3)
        T = np.asarray(part.positions, float)[I]
        lo, hi = T.min(axis=1), T.max(axis=1)
        bad = np.zeros(len(T), bool)
        for a, b, (z0, z1) in zip(A, B, low):
            k = np.flatnonzero((lo[:, :2] <= np.maximum(a, b)).all(axis=1) & (hi[:, :2] >= np.minimum(a, b)).all(axis=1)
                               & (hi[:, 2] > z0 + 0.1) & (lo[:, 2] < z1 + 0.5) & ~bad)
            if not len(k):
                continue
            P = T[k][:, :, :2]
            hit = np.zeros(len(k), bool)
            for e in range(3):
                p, q = P[:, e], P[:, (e + 1) % 3]
                hit |= (cross(q - p, a - p) * cross(q - p, b - p) < 0) & (cross(b - a, p - a) * cross(b - a, q - a) < 0)
            s = np.stack([cross(P[:, (e + 1) % 3] - P[:, e], (a + b) / 2 - P[:, e]) for e in range(3)])
            hit |= (s > 0).all(axis=0) | (s < 0).all(axis=0)
            bad[k[hit]] = True
        if bad.any():
            gone += int(bad.sum())
            part.indices[:] = [tuple(int(v) for v in t) for t in I[~bad]]
    return gone


BEHIND_WALL = 1.1   # m: the ground goes down behind the wall too (under the upper road): a grid triangle
                    # from there down to the lower road stuck out through the wall as a lump


def level_ground(tiles, roads, sink=SINK) -> int:
    """Terrain on the lower road's side of a level wall goes under that road (the ground followed the
    upper road there: check_ground leaves ground that follows a higher overlapping road). Returns the
    vertices lowered."""
    from ..geo import TILE
    by_tile = {(t.i, t.j): t for t in tiles}
    moved = 0
    for r in roads:
        if r.cut is None or r.cut_low is None or r.z is None:
            continue
        d = r.dirs()
        left = np.column_stack([-d[:, 1], d[:, 0]])
        for col, sg in ((1, 1.0), (0, -1.0)):
            act = np.isfinite(r.cut[:, col]) & r.cut_low[:, col]
            for run in _runs(act):
                idx = np.arange(run.start, run.stop)
                if len(idx) < 2:
                    continue
                c = r.cut[idx, col]
                quad_pts = np.concatenate([r.pts[idx], r.pts[idx] + left[idx] * c[:, None]])
                lo, hi = quad_pts.min(axis=0) - 1.0, quad_pts.max(axis=0) + 1.0
                for i in range(int(np.floor(lo[0] / TILE)), int(np.floor(hi[0] / TILE)) + 1):
                    for j in range(int(np.floor(lo[1] / TILE)), int(np.floor(hi[1] / TILE)) + 1):
                        t = by_tile.get((i, j))
                        if t is None:
                            continue
                        Pt = t.positions
                        m = np.flatnonzero((Pt[:, 0] >= lo[0]) & (Pt[:, 0] <= hi[0]) & (Pt[:, 1] >= lo[1]) & (Pt[:, 1] <= hi[1]))
                        if not len(m):
                            continue
                        tt, dist, off = _project_many(Pt[m, :2], r.pts[idx[:-1]], r.pts[idx[1:]])
                        k = dist.argmin(axis=1)
                        rr = np.arange(len(m))
                        o = off[rr, k]
                        tk = tt[rr, k]
                        ck = c[k] + tk * (c[k + 1] - c[k])
                        inside = (tk > 0.0) & (tk < 1.0) | (dist[rr, k] < 0.05)
                        band = inside & (sg * o >= 0.0) & (sg * o <= sg * ck + BEHIND_WALL)
                        if not band.any():
                            continue
                        zs = r.z[idx[k]] + tk * (r.z[idx[k + 1]] - r.z[idx[k]]) - sink - 0.03
                        sel = band & (Pt[m, 2] > zs)
                        Pt[m[sel], 2] = zs[sel]
                        moved += int(sel.sum())
    return moved


# -- bridge structures -----------------------------------------------------------
DECK = 0.9          # deck thickness below the road surface
PARAPET = (0.45, 0.35)   # concrete parapet: width, height above the road
RAIL = 0.75         # railing on top of the parapet


def _face(mesh, mat, pts, want, uv):
    a, b, c = (np.asarray(p, float) for p in pts[:3])
    n = np.cross(b - a, c - a)
    if np.dot(n, want) < 0:
        pts, uv, n = pts[::-1], uv[::-1], -n
    n = n / max(np.linalg.norm(n), 1e-9)
    mesh.add_quad(mat, pts, tuple(n), uv)


def _on_other_road(roads, index, ri, pts, margin=0.3):
    """Points that lie on the carriageway of another (non-bridge) road."""
    out = np.zeros(len(pts), bool)
    if index is None or not len(pts):
        return out
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    pairs = [(oj, si) for oj, si in index.near(lo[0] - 1, lo[1] - 1, hi[0] + 1, hi[1] + 1)
             if not (oj == ri or oj in roads[ri].linked or not (roads[oj].keep[si] or roads[oj].keep[si + 1]))]
    return within_carriageway(roads, pairs, pts, margin) if pairs else out


def within_carriageway(roads, pairs, pts, margin):
    """Points within margin of the carriageway (with its widest flare) of any of the segments."""
    segs = _Segs(roads, pairs)
    hw = segs.hw + np.where(segs.flared, np.maximum(segs.f0, segs.f1), 0.0)
    out = np.zeros(len(pts), bool)
    for c0, c1 in segs.chunks(pts):
        _, dist, _ = _project_many(pts[c0:c1], segs.a, segs.b)
        out[c0:c1] = (dist < hw + margin).any(axis=1)
    return out


def bridge_structures(roads, ground, index=None, rails=None, log=None, beside=None, steel=None, strips=()) -> Mesh:
    """Deck, parapets with railings, piers, abutments (and stone arches) for every bridge (not
    tunnels): see bridges.build. ground(x, y) -> height; rails: [(track polyline, clearance)] that
    piers keep off (bridges.rail_lines)."""
    from . import bridges
    return bridges.build(roads, ground, index, rails=rails, log=log, beside=beside, steel=steel, strips=strips)


# -- route corner fillets ----------------------------------------------------------------------
FILLET_R = 8.0      # kerb radius of the rounded inside corner where the route turns into another street


def route_fillets(roads, route, step=1.0, look=14.0, min_turn=35.0):
    """Rings (local xy) of the asphalt that rounds the INSIDE corner wherever the route turns from
    one street into another. Junction flares are symmetric and get cut back at sharp turns (the outer
    side would reach onto the other road), so the inside corner stayed square and a car following
    the line put its inner wheels on the grass. These rings are paved like a parking area: flush with
    both road edges, the terrain kept under them."""
    if route is None or len(route) < 3:
        return []
    route = np.asarray(route, float)[:, :2]
    seg = np.hypot(*np.diff(route, axis=0).T)
    s = np.r_[0.0, np.cumsum(seg)]
    if s[-1] < 3 * look:
        return []
    at = np.arange(0.0, s[-1], step)
    p = np.column_stack([np.interp(at, s, route[:, 0]), np.interp(at, s, route[:, 1])])
    d = np.gradient(p, axis=0)
    head = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    k = int(look / step)
    turn = np.full(len(p), 0.0)
    turn[k:-k] = head[2 * k:] - head[:-2 * k]
    cand = [roads[ri] for ri, r in enumerate(roads) if r.on_route and r.z is not None and not r.bridge]
    if not cand:
        return []

    def street_at(q):
        best, out = np.inf, None
        for r in cand:
            dd = np.hypot(r.pts[:, 0] - q[0], r.pts[:, 1] - q[1])
            j = int(np.argmin(dd))
            if dd[j] < best:
                best, out = dd[j], (r, j)
        return out if best < 6.0 else None

    rings, used = [], []
    rings_ = [r for r in roads if r.ring and len(r.pts)]
    order = np.argsort(-np.abs(turn))
    for i in order:
        th = turn[i]
        if abs(th) < np.radians(min_turn):
            break
        if abs(th) > np.radians(150) or any(abs(i - u) < 3 * k for u in used):
            continue
        a, b = street_at(p[i - k]), street_at(p[i + k])
        if a is None or b is None:
            continue
        (ra, ja), (rb, jb) = a, b
        if ra is rb or (ra.chain is not None and ra.chain is rb.chain):
            continue                                     # a bend of one street, not a turn
        if ra.ring or rb.ring or any(np.min(np.hypot(*(r.pts - p[i]).T)) < 25.0 for r in rings_):
            continue                                     # roundabouts turn the traffic themselves
        used.append(i)
        side = 1.0 if th > 0 else -1.0                   # inside of the turn: left for a left turn
        da = d[i - k] / np.linalg.norm(d[i - k])
        db = d[i + k] / np.linalg.norm(d[i + k])
        na = side * np.array([-da[1], da[0]])            # normals towards the inside
        nb = side * np.array([-db[1], db[0]])
        ea = ra.pts[ja] + na * ra.hw                     # points on the inner edges
        eb = rb.pts[jb] + nb * rb.hw
        # corner C: intersection of the two inner edge lines
        A = np.column_stack([da, -db])
        if abs(np.linalg.det(A)) < 1e-3:
            continue
        ta, _ = np.linalg.solve(A, eb - ea)
        c = ea + da * ta
        if np.linalg.norm(c - p[i]) > 2.5 * max(ra.hw, rb.hw) + 4.0:
            continue
        phi = np.pi - abs(th)                             # angle of the grass wedge at C
        dist = FILLET_R / np.tan(phi / 2)
        if dist > 18.0:
            continue
        t1, t2 = c - da * dist, c + db * dist
        o = t1 + na * FILLET_R                            # arc centre, on the grass side
        a1 = np.arctan2(*(t1 - o)[::-1])
        a2 = np.arctan2(*(t2 - o)[::-1])
        da_ = (a2 - a1 + np.pi) % (2 * np.pi) - np.pi
        arc = o + FILLET_R * np.column_stack([np.cos(a1 + da_ * np.linspace(0, 1, 12)),
                                              np.sin(a1 + da_ * np.linspace(0, 1, 12))])
        lap = 0.8                                         # runs this far under both carriageways
        ring = np.vstack([c - na * lap - nb * lap, t1 - na * lap, arc, t2 - nb * lap])
        rings.append(ring)
    return rings
