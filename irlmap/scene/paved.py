"""Paved areas: parking lots, squares, forecourts, yards and fuel stations as drivable surfaces.

Sources, merged into one asphalt mask (0.5 m cells per terrain tile):
* OSM polygons (amenity=parking, place=square, area:highway, ...);
* the cadastral survey (sources/cadastre.py, AV land cover Strasse_Weg + uebrige_befestigte): the
  surveyed outlines of streets, junctions, squares and forecourts, wherever the AV has data;
* only where it has none, the aerial photo: grey, unsaturated ground that touches a road in
  built-up parts. On SWISSIMAGE asphalt is bright and nearly colourless (saturation < 0.06),
  gravel, meadows and most roofs are clearly more colourful. (It also took bright patches at
  junctions for paving: the user chose the cadastral survey instead.)

The mask is meshed on a 1 m lattice with marching squares (smooth edges), draped on the final
terrain and eased flush into the road edges (no step, no gap). Minor roads (driveways, parking
aisles) inside a paved area get no ribbon of their own: the area is their surface, one material.
Concrete and stone paving from OSM keep their own polygons and textures.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from .. import parallel
from ..geo import TILE
from ..mesh import Mesh, clean_ring, signed_area, triangulate
from ..sources import imagery
from . import roads as R

CELL = 0.5          # mask resolution (m)
N = int(TILE / CELL)
MARGIN = 64         # mask cells around a tile (32 m) for morphology and connectivity
LIFT = 0.04         # above the terrain
TRACK_CLEAR = 2.3   # m around a track in ballast that is never paved (but where a road crosses it)
HEAVY_CLEAR = 3.5   # m around a main-line / yard track where an AV railway area stays ground (ballast)
BLEND = 2.0         # beyond a road edge the paving eases from the edge height to the ground over this
NEAR_BUILDING = 40.0
VERGE_STRIP = 7.0   # m: away from houses surveyed asphalt beside a road narrower than this stays a verge
HOLE_MAX = 150.0    # m2: enclosed holes up to this size are paved over
SCRAP_MAX = 30.0    # m2: lone paved scraps up to this size are dropped
MAX_EDGE = 1.5      # OSM polygon triangles are subdivided to this edge length
UV_ASPHALT = 12.0   # metres per texture repeat (the road material: 1 repeat per 12 m)
MATERIALS = {       # OSM surface -> material
    "concrete": "pave_concrete", "concrete:plates": "pave_concrete",
    "paving_stones": "pave_stones", "sett": "pave_stones", "cobblestone": "pave_stones",
}
SKIP_SURFACES = {"grass", "grass_paver", "gravel", "fine_gravel", "dirt", "earth", "ground", "unpaved",
                 "compacted", "sand", "mud", "woodchips"}
NO_PAVING = {("natural", "water"), ("waterway", "riverbank"), ("landuse", "quarry"), ("landuse", "railway"),
             ("leisure", "pitch"), ("natural", "bare_rock"), ("natural", "scree")}


def _wanted(tags) -> str | None:
    """Material for an OSM paved area, or None."""
    if tags.get("building") or tags.get("location") == "underground":
        return None
    if tags.get("parking") in ("underground", "multi-storey", "rooftop"):
        return None
    if tags.get("surface") in SKIP_SURFACES:
        return None
    paved = (tags.get("amenity") in ("parking", "fuel", "marketplace")
             or tags.get("highway") in ("pedestrian", "service", "footway") and tags.get("area") == "yes"
             or "area:highway" in tags or tags.get("place") == "square"
             or tags.get("landuse") == "garages")
    if not paved:
        return None
    return MATERIALS.get(tags.get("surface", ""), "pave_asphalt")


def _unpaved(tags) -> bool:
    return any(tags.get(k) == v for k, v in NO_PAVING) or tags.get("surface") in SKIP_SURFACES


# -- mask from the aerial photo ------------------------------------------------------
def _small(img) -> np.ndarray:
    """Ortho tile (with its neighbour border, imagery.PAD) -> (N, N, 3) mean colour per 0.5 m cell,
    row 0 = north."""
    k = img.width * imagery.PAD
    a = np.asarray(img.convert("RGB").resize((N, N), Image.BOX, box=(k, k, img.width - k, img.height - k)))
    a = a.astype(np.float32) / 255
    return a


def _asphalt_like(c) -> np.ndarray:
    lum = c.mean(axis=-1)
    sat = (c.max(axis=-1) - c.min(axis=-1)) / np.maximum(c.max(axis=-1), 1e-3)
    lit = (sat < 0.09) & (lum > 0.38) & (lum < 0.88)
    shade = (sat < 0.14) & (lum > 0.08) & (lum <= 0.38) & (c[..., 2] >= c[..., 0] - 0.01)   # bluish shadow
    return lit | shade


def _dilate(m, r=1):
    for _ in range(r):
        p = np.pad(m, 1)
        m = (p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
             | p[:-2, :-2] | p[:-2, 2:] | p[2:, :-2] | p[2:, 2:])
    return m


def _erode(m, r=1):
    for _ in range(r):
        p = np.pad(m, 1, mode="edge")
        m = (p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
             & p[:-2, :-2] & p[:-2, 2:] & p[2:, :-2] & p[2:, 2:])
    return m


def _reconstruct(seed, allowed, limit=400):
    """Everything in `allowed` connected to `seed`."""
    x = seed & allowed
    for _ in range(limit):
        y = _dilate(x, 2) & allowed
        if (y == x).all():
            break
        x = y
    return x


def _small_parts(mask, max_cells) -> np.ndarray:
    """Connected parts (8-neighbourhood) of mask with at most max_cells cells that do not touch the
    window border (a part on the border may go on in the next tile)."""
    h, w = mask.shape
    im = Image.fromarray(mask.astype(np.int32), "I")
    out = np.zeros_like(mask)
    label = 2
    for y, x in zip(*np.nonzero(mask)):
        if im.getpixel((int(x), int(y))) != 1:
            continue
        ImageDraw.floodfill(im, (int(x), int(y)), label)
        part = np.asarray(im) == label
        n = int(part.sum())
        if n <= max_cells:
            ys, xs = np.nonzero(part)
            if ys.min() > 0 and xs.min() > 0 and ys.max() < h - 1 and xs.max() < w - 1:
                out |= part
        label += 1
    return out


class _Window:
    """Raster of one tile plus MARGIN cells around it (row 0 = north)."""

    def __init__(self, i, j):
        self.i, self.j = i, j
        self.size = N + 2 * MARGIN
        self.x0 = i * TILE - MARGIN * CELL
        self.y1 = (j + 1) * TILE + MARGIN * CELL

    def px(self, pts):
        pts = np.asarray(pts, float)
        return np.column_stack([(pts[:, 0] - self.x0) / CELL, (self.y1 - pts[:, 1]) / CELL])

    def canvas(self):
        return Image.new("L", (self.size, self.size), 0)

    def bbox(self):
        return self.x0, self.y1 - self.size * CELL, self.x0 + self.size * CELL, self.y1


def _road_raster(win, roads, index, which, extra=0.0):
    img = win.canvas()
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = win.bbox()
    for ri, si in index.near(x0, y0, x1, y1):
        r = roads[ri]
        if not (r.keep[si] or r.keep[si + 1]) or not which(r):
            continue
        a, b = r.pts[si], r.pts[si + 1]
        n = r.dirs()[[si, si + 1]]
        left = np.column_stack([-n[:, 1], n[:, 0]])
        hw = r.hw + extra + (np.zeros(2) if r.flare is None else r.flare[[si, si + 1]])
        q = np.array([a + left[0] * hw[0], b + left[1] * hw[1], b - left[1] * hw[1], a - left[0] * hw[0]])
        d.polygon([tuple(p) for p in win.px(q)], fill=255)
    return np.asarray(img) > 0


def _line_raster(win, lines, half):
    """Cells within `half` m of any of the polylines."""
    img = win.canvas()
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = win.bbox()
    w = max(1, int(round(2 * half / CELL)))
    for line in lines:
        lo, hi = line.min(axis=0), line.max(axis=0)
        if hi[0] < x0 - half or lo[0] > x1 + half or hi[1] < y0 - half or lo[1] > y1 + half:
            continue
        xy = [tuple(p) for p in win.px(line)]
        d.line(xy, fill=255, width=w, joint="curve")
    return np.asarray(img) > 0


def _poly_raster(win, rings, outline=0.0):
    img = win.canvas()
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = win.bbox()
    pad = outline + 1
    for ring in rings:
        lo, hi = ring.min(axis=0), ring.max(axis=0)
        if hi[0] < x0 - pad or lo[0] > x1 + pad or hi[1] < y0 - pad or lo[1] > y1 + pad:
            continue
        xy = [tuple(p) for p in win.px(ring)]
        if len(xy) < 3:
            continue
        d.polygon(xy, fill=255)
        if outline > 0:
            d.line(xy + [xy[0]], fill=255, width=int(2 * outline / CELL), joint="curve")
    return np.asarray(img) > 0


def _holed_raster(win, polys):
    """Raster of (outer, [holes]) polygons; a hole only cuts its own polygon."""
    img = win.canvas()
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = win.bbox()
    out = None
    for outer, holes in polys:
        lo, hi = outer.min(axis=0), outer.max(axis=0)
        if hi[0] < x0 or lo[0] > x1 or hi[1] < y0 or lo[1] > y1:
            continue
        if not holes:
            d.polygon([tuple(p) for p in win.px(outer)], fill=255)
            continue
        one = win.canvas()
        od = ImageDraw.Draw(one)
        od.polygon([tuple(p) for p in win.px(outer)], fill=255)
        for h in holes:
            od.polygon([tuple(p) for p in win.px(h)], fill=0)
        m = np.asarray(one) > 0
        out = m if out is None else out | m
    m = np.asarray(img) > 0
    return m if out is None else m | out


def asphalt_masks(ortho, road_tiles, roads, index, building_rings, osm_asphalt, osm_other, unpaved, av=None,
                  rails=(), canopies=(), squares=()):
    """{tile: (N + 2 MARGIN)^2 bool window mask of asphalt}; windows overlap, the core is the tile.
    Tile by tile on all cores."""
    keys = sorted(t for t in road_tiles if t in ortho)
    small = dict(zip(keys, parallel.pmap(_small, [ortho[t] for t in keys], chunksize=4)))
    jobs = []
    for (i, j) in keys:
        big = np.full((3 * N, 3 * N, 3), np.nan, np.float32)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                s = small.get((i + di, j + dj))
                if s is not None:
                    big[(1 - dj) * N:(2 - dj) * N, (di + 1) * N:(di + 2) * N] = s
        jobs.append((i, j, big[N - MARGIN:2 * N + MARGIN, N - MARGIN:2 * N + MARGIN].copy(),
                     av is not None and (i, j) in av.covered))
    shared = (roads, index, building_rings, osm_asphalt, osm_other, unpaved, [] if av is None else av.paved(),
              [] if av is None else av.polys.get("Bahn", []), [np.asarray(r, float) for r in rails],
              [] if av is None else av.polys.get("Verkehrsinsel", []),
              [] if av is None else av.polys.get("Trottoir", []), list(canopies),
              [(s.hull, s.middle) for s in squares])
    return {(i, j): m for (i, j, _, _), m in zip(jobs, parallel.pmap_shared(_tile_mask, shared, jobs))
            if m is not None}


def _tile_mask(shared, job):
    """Asphalt mask of one tile window (runs in a worker process), None if there is none."""
    roads, index, building_rings, osm_asphalt, osm_other, unpaved, av_paved, av_rail, rails, av_isles, av_walks, canopies, squares = shared
    i, j, c, surveyed = job
    win = _Window(i, j)
    cand = _asphalt_like(np.nan_to_num(c, nan=0.0))
    cc = np.nan_to_num(c, nan=0.0)
    green = (cc[..., 1] > cc[..., 0] * 1.04) & (cc[..., 1] > cc[..., 2] * 1.04) & ~cand
    near = _poly_raster(win, building_rings, outline=NEAR_BUILDING)
    houses = _dilate(_poly_raster(win, building_rings), 1)
    osm = _poly_raster(win, osm_asphalt)
    on_road = _road_raster(win, roads, index, lambda r: not r.bridge, extra=0.5)
    if surveyed:
        # Cadastral survey: streets (with their junction corners), squares, forecourts as surveyed.
        # Not on gravel tracks (their own surface), and away from houses only where the photo shows
        # asphalt (the AV also has field roads as Strasse_Weg).
        av = _holed_raster(win, av_paved)
        if av_rail:
            # Railway land of the survey with no main-line track on it is tram land in the street
            # (Escher-Wyss-Platz, tram stops, loops under bridges): asphalt, not the smeared photo.
            # Lawn tracks stay green, ballast beds of real tracks stay ground.
            tram = _holed_raster(win, av_rail)
            if tram.any():
                av |= tram & ~_line_raster(win, rails, HEAVY_CLEAR) & ~green & ~houses
        # Under open roofs (bus station, forecourt canopy) the survey says "building" and the photo shows the
        # roof: one saw holes with roof pictures in the ground. It is paved, but not where trains run.
        if canopies:
            av |= _poly_raster(win, canopies) & ~_line_raster(win, rails, HEAVY_CLEAR) & ~_holed_raster(win, av_rail) & ~houses
        # Traffic islands are paved unless green: where no kerbed island is built (it would stand in a
        # lane) the smeared photo showed in the middle of the junction.
        if av_isles:
            small = [p for p in av_isles if abs(signed_area(np.asarray(p[0], float))) < ISLE_SMALL]
            av |= _holed_raster(win, av_isles) & ~green
            isles = _holed_raster(win, small)
            av |= isles
        else:
            isles = np.zeros_like(av)
        if not av.any() and not osm.any():
            return None
        gravel = _road_raster(win, roads, index, lambda r: not r.bridge and r.surface == "gravel", extra=1.0)
        # (only green photo pixels away from houses are left out (field roads surveyed as streets):
        # light concrete forecourts and driveways are not "asphalt-like" in the photo and came out
        # full of holes with the grass showing through)
        # (OSM landuse=railway does not stop surveyed paving: the whole rail corridor is tagged so, with
        # its car parks, platforms and yards in it; the photo showed smeared parked cars there)
        no_pave = [r for r, rail in unpaved if not rail]
        paved = (av & ~gravel & (near | _dilate(cand, 2) | ~green | isles) & ~houses & ~_poly_raster(win, no_pave)) | osm
        paved &= ~_poly_raster(win, osm_other)
        # Out of town the survey's strip beside the carriageway is a verge, no asphalt: paved, it stood on
        # concrete walls of its own along every bank (mountain road test).
        beside = paved & ~_road_raster(win, roads, index, lambda r: not r.bridge) & ~near
        k = int(VERGE_STRIP / 2 / CELL)
        paved &= ~(beside & ~_dilate(_erode(beside, k), k))
        paved = _dilate(_erode(paved, 1), 1) | osm             # no slivers under 1 m
        base = paved | on_road                                 # seams between polygons and roads
        paved |= _erode(_dilate(base, 3), 3) & ~base & ~houses & (av | ~green)
        # Wide surveyed footways (squares at tram stops and junctions): paved, also under the strip our own
        # sidewalk takes along the road; the photo with its smeared cars and plants lay there.
        if av_walks:
            wide = _holed_raster(win, av_walks) & ~_road_raster(win, roads, index, lambda r: not r.bridge, extra=WALK_STRIP)
            paved |= _dilate(_erode(wide & ~houses, 1), 1) & ~houses
    else:
        if not (cand & near).any() and not osm.any():
            return None
        cand = (cand & near & ~houses & ~_poly_raster(win, [r for r, _ in unpaved])) | osm
        cand &= ~_poly_raster(win, osm_other)
        cand = _erode(_dilate(cand, 1), 1)                       # close speckles
        cand = _dilate(_erode(cand, 2), 2) | osm                 # drop strips under 2 m
        paved = _reconstruct(on_road, cand | osm) | osm
        paved = _dilate(_erode(paved, 2), 2) | osm                 # no strips under 2 m
        # Fill holes and notches up to 6 m (parked cars, markings, manholes, shadows) unless they
        # are green (gardens, lawns, trees stay).
        # Roads count as paved here, so a strip between a square and the street is closed as well.
        base = paved | on_road
        paved |= _erode(_dilate(base, 6), 6) & ~base & ~green & ~houses & near
    # Small enclosed holes are filled whatever they show (a tree crown, a flower bed, a bright
    # car); scraps of paving on their own are dropped.
    paved |= _small_parts(~(paved | on_road), int(HOLE_MAX / CELL ** 2)) & ~houses
    paved &= ~_small_parts(paved & ~osm, int(SCRAP_MAX / CELL ** 2))
    # Up to the house walls: the strip between the paving and a wall showed the photo (the roof's edge and
    # its shadow, purple at Basel's Marktplatz).
    walls = _poly_raster(win, building_rings)
    k = int(WALL_BAND / CELL)
    paved |= _dilate(paved, k + 1) & _dilate(walls, k) & ~_erode(walls, k) & ~(green & ~_dilate(walls, 1))
    # Tracks in ballast run on through whatever the survey calls a street there (it shows the bridge over a
    # rail yard): only a road at their level crosses them.
    if len(rails):
        paved &= ~_line_raster(win, rails, TRACK_CLEAR) | _road_raster(win, roads, index, lambda r: not r.bridge, extra=1.0)
    for hull, middle in squares:           # (a town square: all of it but its gravel middle, squares.py)
        paved = (paved | (_poly_raster(win, [hull]) & ~houses)) & ~_poly_raster(win, [middle])
    # The carriageways of real streets stay their own surface; the paving runs 1 m under their
    # edges, so there is never a gap between the two.
    paved &= ~_road_raster(win, roads, index, lambda r: not r.bridge and (r.priority >= 4 or r.on_route),
                           extra=-1.0)
    # Roundabout islands are their own flat concrete disc (roadside._roundabouts).
    ang = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    paved &= ~_poly_raster(win, [c + (rin - 0.2) * np.column_stack([np.cos(ang), np.sin(ang)])
                                 for c, rin, _ in R.islands(roads)])
    return paved if paved[MARGIN:MARGIN + N, MARGIN:MARGIN + N].any() else None


# -- surface heights -------------------------------------------------------------------
def _edge_surface(roads, index, x, y, reach):
    """Per point: distance beyond the nearest drivable road edge (negative on it) and the road
    surface height at the point (clamped to the edge). Roads drawn by a paved area do not count."""
    k = np.full(len(x), np.inf)
    zs = np.zeros(len(x))
    p = np.column_stack([x, y])
    cells, shown = {}, {}
    for n, key in enumerate(map(tuple, np.floor(p / 16.0).astype(int))):
        cells.setdefault(key, []).append(n)
    for (cx, cy), ids in cells.items():
        ids = np.array(ids)
        q = p[ids]
        for ri, si in index.near(cx * 16 - reach, cy * 16 - reach, cx * 16 + 16 + reach, cy * 16 + 16 + reach):
            r = roads[ri]
            if ri not in shown:
                shown[ri] = R.drawn(r)
            if not (shown[ri][si] and shown[ri][si + 1]):     # only segments that are drawn
                continue
            if r.bridge:
                continue          # (paving under a bridge stays on the ground)
            t, dist, off = R._project(q, r.pts[si], r.pts[si + 1])
            hw = r.hw + (0.0 if r.flare is None else r.flare[si] * (1 - t) + r.flare[si + 1] * t)
            kk = dist - hw
            # Beyond the last drawn segment there is no road: the round cap of the distance test
            # (half width + flare, several metres at a junction) must not count as carriageway.
            n = len(r.pts)
            cap = ((t <= 0.0) & (si == 0 or not shown[ri][si - 1])) | \
                ((t >= 1.0) & (si + 2 >= n or not shown[ri][min(si + 2, n - 1)]))
            kk = np.where(cap & (kk <= 0), BLEND, kk)
            better = kk < k[ids]
            if better.any():
                k[ids[better]] = kk[better]
                zs[ids[better]] = r.surface_z(si, t[better], off[better])
    return k, zs


SMOOTH_WIDE = 3.5  # second smoothing ring (m)
SMOOTH_R = 1.2     # paving follows the ground averaged over this radius (a car park is smooth; the
                   # 0.5 m terrain model has kerbs, walls and noise that showed as small ledges)
BLEND_MAX = 5.0    # the higher a road edge stands above the ground, the longer the paving eases down


RIM_ABOVE = 0.015   # the outer rim of a paved area lies this far above the terrain (no slab edge)
RIM_ROAD = 1.0      # ... unless it is within this of a road edge (there it meets the road)
EDGE_DIP = 0.6      # within this inside a road edge the hidden paving is only EDGE_UNDER below it
EDGE_UNDER = 0.015
ISLE_SMALL = 150.0  # m2: traffic islands up to this size are paved whatever the photo shows
WALK_STRIP = -1.0   # m from the road edge where surveyed footways start to be paved: they run on under our
                    # own sidewalk (1.8 m or less; the photo showed in the strip left beside it, Bern)
SCRAP = 25.0        # m2: loose pieces left over beside a drop
LEDGE = 1.0         # ... if they also climb more than this
STEEP = 0.55        # paving triangles steeper than this are left out (a slab draped down an
                    # escarpment, an asphalt "hill"): the terrain shows there


def _heights(pts, ground, roads, index, rim=None):
    """Paving heights: on the (smoothed) terrain, flush with road edges, hidden just under road
    surfaces. rim: vertices on the outer edge of the paving, laid onto the terrain itself."""
    def at(dx, dy):
        return np.array([np.nan if v is None else float(v) for v in (ground(a + dx, b + dy) for a, b in pts)])
    ring = [at(0.0, 0.0)] + [at(SMOOTH_R * np.cos(t), SMOOTH_R * np.sin(t)) for t in np.arange(6) * np.pi / 3]
    # a second, wider ring: squares and yards are even surfaces (the 1.2 m mean still showed every
    # wave of the terrain model: "concrete squares not flat")
    wide = [at(SMOOTH_WIDE * np.cos(t), SMOOTH_WIDE * np.sin(t)) for t in (np.arange(8) + 0.5) * np.pi / 4]
    zg = np.nanmean(np.vstack(ring + wide), axis=0)
    zg = np.where(np.isnan(zg), ring[0], zg)
    # never more than LIFT - 1 cm under the real ground (the terrain would show through)
    zg = np.where(np.isnan(ring[0]), zg, np.maximum(zg, ring[0] - LIFT + 0.01))
    k, zs = _edge_surface(roads, index, pts[:, 0], pts[:, 1], BLEND_MAX + 8.0)
    z = zg + LIFT
    under = k <= 0
    z[under] = np.minimum(zs[under] - 0.05, zg[under] + LIFT)   # hidden under the road, never above it
    # Just inside the edge the paving stays right under the road: a vertex 5 cm down (or down at the
    # ground) made the triangle that crosses the edge dip, a step of up to 8 cm beside the asphalt.
    edge = under & (k > -EDGE_DIP)
    z[edge] = zs[edge] - EDGE_UNDER
    # ease from the road edge to the ground: at most ~8 % (a ramp you drive over, not a ledge)
    blend = np.clip(BLEND + 12.0 * np.abs(np.nan_to_num(zs - zg)), BLEND, BLEND_MAX)
    near = (k > 0) & (k < blend)
    a = np.clip(k[near] / blend[near], 0, 1)
    a = a * a * (3 - 2 * a)
    # (no floor at the ground here: where the road lies in a cut, lower than the smoothed terrain
    # beside it, a floor of ground + 2 cm left the paving standing as a ledge over the road edge,
    # most of the >= 10 cm steps of the audit; the terrain is capped under the paving, PaveCap)
    z[near] = (1 - a) * (zs[near] - EDGE_UNDER) + a * (zg[near] + LIFT)
    if rim is not None:
        # The rim lies on the terrain (it floated up to 1.9 m over the grass, 38 % of all rims
        # more than 8 cm: a slab with a dark gap under it).
        r = rim & (k > RIM_ROAD) & ~np.isnan(ring[0])
        z[r] = ring[0][r] + RIM_ABOVE
    return z


# -- meshing ---------------------------------------------------------------------------
def _lattice_field(mask):
    """Corner values (129 x 129, [b, a] = y, x upwards) from a window mask: share of paved cells
    in the 2 x 2 m around each 1 m lattice corner."""
    m = mask.astype(np.float32)
    k = int(round(1.0 / CELL))           # cells per lattice step
    n = int(TILE) + 1
    f = np.zeros((n, n), np.float32)
    for b in range(n):
        rr = MARGIN + N - b * k          # row of the cell boundary at this y
        for_rows = m[rr - 2:rr + 2]
        cs = MARGIN + np.arange(n) * k
        # mean of the 4 x 4 cells around each corner
        acc = np.zeros(n, np.float32)
        for dc in range(-2, 2):
            acc += for_rows[:, cs + dc].sum(axis=0)
        f[b] = acc / 16.0
    return f


def _march(f, x0, y0):
    """Marching squares (threshold 0.5) on corner field f[b, a] -> list of convex polygons (local xy)."""
    inside = f >= 0.5
    polys = []
    full = inside[:-1, :-1] & inside[1:, :-1] & inside[:-1, 1:] & inside[1:, 1:]
    some = inside[:-1, :-1] | inside[1:, :-1] | inside[:-1, 1:] | inside[1:, 1:]
    for b, a in zip(*np.nonzero(full)):
        q = [(x0 + a, y0 + b), (x0 + a + 1, y0 + b), (x0 + a + 1, y0 + b + 1), (x0 + a, y0 + b + 1)]
        if (a + b) % 2:          # split along the same diagonal as the terrain cell below (terrain._grid)
            q = q[1:] + q[:1]
        polys.append(np.array(q, float))
    for b, a in zip(*np.nonzero(some & ~full)):
        corners = [(a, b), (a + 1, b), (a + 1, b + 1), (a, b + 1)]
        vals = [f[cb, ca] for ca, cb in corners]
        poly = []
        for k in range(4):
            (ca, cb), v = corners[k], vals[k]
            (na, nb), w = corners[(k + 1) % 4], vals[(k + 1) % 4]
            if v >= 0.5:
                poly.append((x0 + ca, y0 + cb))
            if (v >= 0.5) != (w >= 0.5):
                t = (0.5 - v) / (w - v)
                poly.append((x0 + ca + t * (na - ca), y0 + cb + t * (nb - cb)))
        if len(poly) >= 3:
            polys.append(np.array(poly, float))
    return polys


def _add_polys(mesh, mat, polys, ground, roads, index, uv_scale):
    """Fan-triangulated convex polygons, shared vertices, draped heights, smooth normals."""
    return _append(mesh, mat, _poly_arrays(polys, ground, roads, index, uv_scale))


def _append(mesh, mat, arrays):
    if arrays is None:
        return 0
    pos, vn, uv, tris = arrays
    part = mesh.part(mat)
    base = len(part.positions)
    part.positions += [tuple(v) for v in pos]
    part.normals += [tuple(v) for v in vn]
    part.uvs += [tuple(v) for v in uv]
    part.indices += [tuple(int(v) + base for v in t) for t in tris]
    return len(tris)


def _tile_paving(shared, job):
    """Paving triangles of one tile (runs in a worker process)."""
    ground, roads, index = shared
    (i, j), m = job
    return _poly_arrays(_march(_lattice_field(m), i * TILE, j * TILE), ground, roads, index, UV_ASPHALT, smooth=True)


CLIFF, CLIFF_H = 0.7, 0.8      # grade and height (m) of a paving triangle that is no driveway but a wall


def drop_cliffs(mesh, want=None) -> int:
    """Paving triangles standing between two levels (a square beside a cut: 5 m of upright asphalt) are
    taken out before the edge walls are built: a retaining wall stands there then."""
    gone = 0
    for mat, part in mesh.parts.items():
        if not len(part.indices) or (want is not None and not want(mat)):
            continue
        tri = np.asarray(part.indices, int).reshape(-1, 3)
        a = np.asarray(part.positions, float)[tri]
        n = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])
        steep = np.hypot(n[:, 0], n[:, 1]) > CLIFF * np.abs(n[:, 2])
        bad = (np.ptp(a[..., 2], axis=1) > CLIFF_H) & steep
        if want is None and bad.any():
            bad &= ~_low_bank(a, steep)
        if bad.any():
            gone += int(bad.sum())
            part.indices[:] = [tuple(int(v) for v in t) for t in tri[~bad]] if isinstance(part.indices[0], (tuple, list)) \
                else tri[~bad].ravel().tolist()
    return gone


def drop_lowered(mesh, before) -> int:
    """Paving that the main roads' clearing pulled down (before: positions per material before it) and
    that hangs steeply from the bank to the road now is taken out: asphalt cliffs of 1-5 m."""
    gone = 0
    for mat, part in mesh.parts.items():
        P, Q = np.asarray(part.positions, float), before.get(mat)
        if Q is None or not len(part.indices) or len(Q) != len(P):
            continue
        tri = np.asarray(part.indices, int).reshape(-1, 3)
        moved = np.abs(P[:, 2] - Q[:, 2]) > 0.3
        a = P[tri]
        n = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])
        steep = np.abs(n[:, 2]) < np.linalg.norm(n, axis=1) / np.sqrt(1 + STEEP * STEEP)
        bad = moved[tri].any(axis=1) & steep
        if bad.any():
            bad &= ~_low_bank(a, steep)
        if bad.any():
            gone += int(bad.sum())
            part.indices[:] = [tuple(int(v) for v in t) for t in tri[~bad]] if isinstance(part.indices[0], (tuple, list)) \
                else tri[~bad].ravel().tolist()
    return gone


def _scraps(p, tris, on_border):
    """Triangles of connected pieces under SCRAP m2 that do not reach the tile border."""
    n = len(tris)
    root = np.arange(n)

    def find(a):
        while root[a] != a:
            root[a] = root[root[a]]
            a = root[a]
        return a
    # joined over shared edges (corner to corner is not joined)
    e = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    who = np.tile(np.arange(n), 3)
    o = np.lexsort((e[:, 1], e[:, 0]))
    same = (e[o[1:]] == e[o[:-1]]).all(axis=1)
    for a, b in zip(who[o[:-1][same]].tolist(), who[o[1:][same]].tolist()):
        ra, rb = find(a), find(b)
        root[max(ra, rb)] = min(ra, rb)
    lab = np.array([find(a) for a in range(n)])
    a, b, c = p[tris[:, 0], :2], p[tris[:, 1], :2], p[tris[:, 2], :2]
    area = np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])) / 2
    total = np.bincount(lab, area, minlength=n)
    keeps = np.zeros(n, bool)
    np.logical_or.at(keeps, lab, on_border[tris].any(axis=1))
    return (total[lab] < SCRAP) & ~keeps[lab]


BANK_MAX = 1.1       # m: a step this low in the middle of the paving stays as a bank; from there on a wall takes over
BANK_NEAR = 1.6      # m round a triangle that its height is measured over


def _low_bank(T, steep):
    """Which of the steep triangles T (n, 3, 3) belong to a low step (beside the mouth of a ramp): cutting them out
    left a torn edge there, as no wall is built for a step that low."""
    out = np.zeros(len(T), bool)
    k = np.flatnonzero(steep)
    if not len(k):
        return out
    P = T[k].reshape(-1, 3)
    cell = np.floor(P[:, :2] / BANK_NEAR).astype(np.int64)
    by = {}
    for i, c in enumerate(map(tuple, cell.tolist())):
        by.setdefault(c, []).append(i)
    for i in k:
        c = T[i].mean(axis=0)
        a, b = int(np.floor(c[0] / BANK_NEAR)), int(np.floor(c[1] / BANK_NEAR))
        near = P[[j for u in (-1, 0, 1) for v in (-1, 0, 1) for j in by.get((a + u, b + v), ())]]
        z = near[np.hypot(near[:, 0] - c[0], near[:, 1] - c[1]) < BANK_NEAR, 2]
        out[i] = len(z) > 0 and np.ptp(z) <= BANK_MAX
    return out


EASE_AREA = 90.0     # m2: up to this size a steep patch in a square is a hump, beyond it a drop with a wall
EASE_WALL = 3.5      # m of height round a triangle (BANK_NEAR) that no slope can take up, in a hump ...
EASE_TAIL = 2.5      # ... and in a drop (within EASE_WIDE m, or a long even slope seemed low): only its low ends
EASE_WIDE = 3.2      # run out as a slope, the rest gets its wall
EASE_RINGS = 16      # triangles around a patch that are smoothed with it
EASE_GRADE = 0.62    # steeper than this afterwards: left out as before
EASE_RIM = 1.5       # m an outer edge vertex may move up or down for it


def _groups(tris):
    """Number of the connected piece (over shared vertices) of every triangle."""
    ids, t = np.unique(tris, return_inverse=True)
    t = t.reshape(-1, 3)
    lab = np.arange(len(ids))
    while True:
        low = lab[t].min(axis=1)
        new = lab.copy()
        for c in range(3):
            np.minimum.at(new, t[:, c], low)
        if (new == lab).all():
            return lab[t[:, 0]]
        lab = new


def _relief(T, k, radius):
    """Height of the steep surface (triangles k of T, (n, 3, 3)) within radius of each of them."""
    P = T[k].reshape(-1, 3)
    by = {}
    for i, c in enumerate(map(tuple, np.floor(P[:, :2] / radius).astype(np.int64).tolist())):
        by.setdefault(c, []).append(i)
    out = np.zeros(len(k))
    for n, i in enumerate(k):
        c = T[i].mean(axis=0)
        a, b = int(np.floor(c[0] / radius)), int(np.floor(c[1] / radius))
        near = P[[j for u in (-1, 0, 1) for v in (-1, 0, 1) for j in by.get((a + u, b + v), ())]]
        h = near[np.hypot(near[:, 0] - c[0], near[:, 1] - c[1]) < radius, 2]
        out[n] = np.ptp(h) if len(h) else 0.0
    return out


def _ease(xy, z, tris, steep, fixed, rim):
    """Small steep patches in the middle of a paved area were left out: rock stood in the square, with a torn
    edge round it. The paving around such a patch is smoothed until the patch is a slope; the low ends of a real
    drop run out the same way. What no slope can take up is left out as before (a wall belongs there).
    Returns (heights, steep triangles)."""
    k = np.flatnonzero(steep)
    old = np.nan_to_num(z)
    lab = np.unique(_groups(tris[k]), return_inverse=True)[1].ravel()
    a, b, c = (xy[tris[k, i]] for i in range(3))
    area = np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])) / 2
    small = np.bincount(lab, area)[lab] <= EASE_AREA
    T = np.column_stack([xy, old])[tris]
    wall = np.where(small, _relief(T, k, BANK_NEAR) > EASE_WALL, _relief(T, k, EASE_WIDE) > EASE_TAIL)
    # (the rim of a high slope measures lower than its middle: no low end, it goes with the slope)
    for _ in range(2):
        at = np.zeros(len(xy), bool)
        at[tris[k[wall & ~small]]] = True
        wall |= ~small & at[tris[k]].any(axis=1)
    if wall.all():
        return z, steep
    core = np.zeros(len(tris), bool)
    core[k[wall]] = True
    hot = np.zeros(len(xy), bool)
    hot[tris[k[~wall]]] = True
    for _ in range(EASE_RINGS):
        hot[tris[hot[tris].any(axis=1) & ~core]] = True
    mine = np.flatnonzero(hot[tris].any(axis=1) & ~core)
    ids, T = np.unique(tris[mine], return_inverse=True)         # (only that part of the tile)
    T = T.reshape(-1, 3)
    p, h0, edge = xy[ids], old[ids], rim[ids]
    free = hot[ids] & ~fixed[ids]
    # (the two sides of a drop are not joined: each stays at its own height)
    e = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1), axis=0)
    i, j = np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]])
    w = 1.0 / np.maximum(np.hypot(*(p[i] - p[j]).T), 0.2)
    sw = np.bincount(i, w, minlength=len(ids))
    h = h0.copy()
    for _ in range(800):
        m = np.bincount(i, w * h[j], minlength=len(ids)) / sw
        m = np.where(edge, np.clip(m, h0 - EASE_RIM, h0 + EASE_RIM), m)
        h = np.where(free, m, h)
    q = np.column_stack([p, h])
    n = np.cross(q[T[:, 1]] - q[T[:, 0]], q[T[:, 2]] - q[T[:, 0]])
    z, steep = z.copy(), steep.copy()
    keep = ~np.isnan(z[ids])
    z[ids[keep]] = h[keep]
    steep[mine] = np.hypot(n[:, 0], n[:, 1]) > EASE_GRADE * np.abs(n[:, 2])
    return z, steep


def _teeth(tris, keep, rounds=4):
    """Beside dropped triangles: those that lost two or three neighbours to the drop go too, so the new
    edge has no saw teeth and no single triangles stick out into the slope."""
    e = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    _, inv, cnt = np.unique(e, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    keep = keep.copy()
    for _ in range(rounds):
        now = np.bincount(inv, np.tile(keep, 3), minlength=len(cnt))
        lost = ((cnt == 2) & (now < 2))[inv].reshape(3, -1).sum(axis=0)
        bad = keep & (lost >= 2)
        if not bad.any():
            break
        keep &= ~bad
    return keep


def _steep(xy, z, tris):
    p3 = np.column_stack([xy, np.nan_to_num(z)])
    fn = np.cross(p3[tris[:, 1]] - p3[tris[:, 0]], p3[tris[:, 2]] - p3[tris[:, 0]])
    return np.abs(fn[:, 2]) < np.linalg.norm(fn, axis=1) / np.sqrt(1 + STEEP * STEEP)


WALL_BAND = 1.0      # m either side of a house wall where paving beside it is closed up to the wall
RIM_MOVE = 0.45      # m an edge vertex moves at most when the outline is smoothed


def _smooth_rim(xy, tris, edges, fixed, rounds=4):
    """The outline of a paved area without the steps of its raster: every edge vertex drifts towards the
    middle of its two neighbours along the edge (at most RIM_MOVE). A vertex whose move would fold a
    triangle stays where it was."""
    n = len(xy)
    deg = np.bincount(edges.ravel(), minlength=n)
    free = (deg == 2) & ~fixed
    if not free.any():
        return xy
    nb = np.zeros((n, 2), np.int64)
    fill = np.zeros(n, np.int64)
    for a, b in np.concatenate([edges, edges[:, ::-1]]).tolist():
        if fill[a] < 2:
            nb[a, fill[a]] = b
            fill[a] += 1

    def area(p):
        a, b, c = p[tris[:, 0]], p[tris[:, 1]], p[tris[:, 2]]
        return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])

    p = xy.astype(float).copy()
    for _ in range(rounds):
        p[free] = 0.5 * p[free] + 0.25 * (p[nb[free, 0]] + p[nb[free, 1]])
    d = p - xy
    L = np.maximum(np.hypot(*d.T), 1e-9)
    p = xy + d * np.minimum(1.0, RIM_MOVE / L)[:, None]
    a0 = area(xy)
    for _ in range(12):
        a1 = area(p)
        bad = (a0 * a1 < 0) | (np.abs(a1) < 0.1 * np.abs(a0))
        if not bad.any():
            return p
        back = np.unique(tris[bad])
        p[back] = xy[back]
    return xy


def _poly_arrays(polys, ground, roads, index, uv_scale, smooth=False):
    """(positions, normals, uvs, triangles) arrays for _add_polys, None if nothing is left."""
    if not polys:
        return None
    keys, verts, tris = {}, [], []
    for poly in polys:
        ids = []
        for p in poly:
            key = (round(p[0] * 100), round(p[1] * 100))
            if key not in keys:
                keys[key] = len(verts)
                verts.append(p)
            ids.append(keys[key])
        for k in range(1, len(ids) - 1):
            if len({ids[0], ids[k], ids[k + 1]}) == 3:
                tris.append((ids[0], ids[k], ids[k + 1]))
    if not tris:                    # (only degenerate slivers in this tile)
        return None
    xy = np.array(verts)
    tris = np.array(tris, np.int64)
    # outer edge: edges of one triangle only, not on a tile border (the next tile goes on there)
    e = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    ue, cnt = np.unique(e, axis=0, return_counts=True)
    rim = np.zeros(len(xy), bool)
    rim[ue[cnt == 1].ravel()] = True
    on_border = (np.abs(xy / TILE - np.round(xy / TILE)) * TILE < 0.01).any(axis=1)
    if smooth:
        xy = _smooth_rim(xy, tris, ue[cnt == 1], on_border)
    z = _heights(xy, ground, roads, index, rim & ~on_border)
    good = ~np.isnan(z[tris]).any(axis=1)
    tris = tris[good]
    if not len(tris):
        return None
    # An edge vertex lies on the terrain; beside a terrace that is metres lower (or higher), and the
    # steep triangle it made was left out: the edge ended in a row of saw teeth, the wall behind them.
    # Such a vertex stays at the height of the paving next to it, the wall is built to the ground there.
    outer = rim & ~on_border
    for _ in range(3):
        bad = _steep(xy, z, tris)
        if not bad.any():
            break
        t = tris[bad]
        inner = ~outer[t]
        cnt = inner.sum(axis=1)
        use = (cnt > 0) & (cnt < 3)
        if not use.any():
            break
        mean = (np.where(inner, z[t], 0.0).sum(axis=1) / np.maximum(cnt, 1))[use]
        su, nu = np.zeros(len(xy)), np.zeros(len(xy))
        for c in range(3):
            m = outer[t[use, c]]
            np.add.at(su, t[use, c][m], mean[m])
            np.add.at(nu, t[use, c][m], 1.0)
        z = np.where(nu > 0, su / np.maximum(nu, 1), z)
        outer = outer & (nu == 0)           # (settled: a corner of rim vertices only follows them next)
    # (a single ledge inside the paving stays: a hole in the road is worse than a steep half metre)
    st = _steep(xy, z, tris)
    share = np.bincount(tris.ravel(), np.repeat(st, 3), minlength=len(xy)) \
        / np.maximum(np.bincount(tris.ravel(), minlength=len(xy)), 1)
    # (on a slope that is steep all over everything goes: single kept triangles made a checkerboard)
    zone = (share[tris] >= 0.5).all(axis=1)
    steep = (st & (np.ptp(z[tris], axis=1) > LEDGE)) | zone
    if steep.any():
        steep &= ~_low_bank(np.column_stack([xy, np.nan_to_num(z)])[tris], st | zone)
    if steep.any():
        k = _edge_surface(roads, index, xy[:, 0], xy[:, 1], 2.0)[0]
        z, steep = _ease(xy, z, tris, steep, fixed=on_border | (k < 1.0), rim=rim)
    tris = tris[_teeth(tris, ~steep)] if steep.any() else tris
    if steep.any() and len(tris):
        # (a survey polygon that runs over a quay wall onto the bank below left single triangles down
        # there: pieces cut off by the dropped ones go too, unless they carry on in the next tile)
        tris = tris[~_scraps(xy, tris, on_border)]
        if smooth and len(tris):            # the edge along the slope runs smoothly like the outer one
            e = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
            ue, cnt = np.unique(e, axis=0, return_counts=True)
            new = _smooth_rim(xy, tris, ue[cnt == 1], on_border | rim)
            moved = (new != xy).any(axis=1)
            if moved.any():
                zm = _heights(new[moved], ground, roads, index, np.zeros(int(moved.sum()), bool))
                z[moved] = np.where(np.isnan(zm), z[moved], zm)
                xy = new
    if not len(tris):
        return None
    pos = np.column_stack([xy, np.nan_to_num(z)])
    fn = np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]])
    flip = fn[:, 2] < 0
    tris[flip] = tris[flip][:, [0, 2, 1]]
    fn[flip] = -fn[flip]
    vn = np.zeros_like(pos)
    for c in range(3):
        np.add.at(vn, tris[:, c], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-9)
    return pos, vn, xy / uv_scale, tris


def _subdivide(tris: np.ndarray) -> np.ndarray:
    """Split triangles (n, 3, 2) at their longest edge until every edge is short enough."""
    done, todo = [], tris
    for _ in range(14):
        if not len(todo):
            break
        e = np.stack([np.linalg.norm(todo[:, (k + 1) % 3] - todo[:, k], axis=1) for k in range(3)], 1)
        long = e.max(axis=1) > MAX_EDGE
        done.append(todo[~long])
        t = todo[long]
        if not len(t):
            todo = t
            break
        k = e[long].argmax(axis=1)
        a = t[np.arange(len(t)), k]
        b = t[np.arange(len(t)), (k + 1) % 3]
        c = t[np.arange(len(t)), (k + 2) % 3]
        m = (a + b) / 2
        todo = np.concatenate([np.stack([a, m, c], 1), np.stack([m, b, c], 1)])
    done.append(todo)
    return np.concatenate(done)


class Paved:
    """Result: the mesh plus a lookup of where paving is (for verges, posts and trees)."""

    def __init__(self, mesh, masks, osm_rings):
        self.mesh = mesh
        self.masks = masks
        self.osm_rings = osm_rings

    def at(self, x, y) -> np.ndarray:
        x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
        out = np.zeros(len(x), bool)
        i, j = np.floor(x / TILE).astype(int), np.floor(y / TILE).astype(int)
        for key in set(zip(i.tolist(), j.tolist())):
            m = self.masks.get(key)
            if m is None:
                continue
            sel = (i == key[0]) & (j == key[1])
            col = MARGIN + ((x[sel] - key[0] * TILE) / CELL).astype(int)
            row = MARGIN + N - 1 - ((y[sel] - key[1] * TILE) / CELL).astype(int)
            out[sel] = m[np.clip(row, 0, m.shape[0] - 1), np.clip(col, 0, m.shape[1] - 1)]
        for ring in self.osm_rings:
            lo, hi = ring.min(axis=0), ring.max(axis=0)
            box = (x >= lo[0]) & (x <= hi[0]) & (y >= lo[1]) & (y <= hi[1])
            if box.any():
                out[box] |= _in_ring(np.column_stack([x[box], y[box]]), ring)
        return out


def _in_ring(p, ring):
    inside = np.zeros(len(p), bool)
    xs, ys = ring[:, 0], ring[:, 1]
    for k in range(len(ring)):
        x1, y1, x2, y2 = xs[k - 1], ys[k - 1], xs[k], ys[k]
        cross = ((y1 > p[:, 1]) != (y2 > p[:, 1])) & \
            (p[:, 0] < (x2 - x1) * (p[:, 1] - y1) / np.where(y2 == y1, 1e-12, y2 - y1) + x1)
        inside ^= cross
    return inside


def build(areas, region, roads, index, ground, ortho=None, road_tiles=(), building_rings=(), log=print,
          av=None, rails=(), canopies=(), squares=()) -> Paved:
    """ground(x, y) -> exact height of the final terrain mesh (or None outside)."""
    mesh = Mesh()
    asphalt, other, unpaved = [], [], []
    for a in areas:
        if not a.outers:
            continue
        ring = clean_ring(np.asarray(a.outers[0], float))
        if len(ring) < 3:
            continue
        mat = _wanted(a.tags)
        if mat is None:
            if _unpaved(a.tags):
                unpaved.append((ring, a.tags.get("landuse") == "railway"))
            continue
        if abs(signed_area(ring)) < 20 or not region.contains(*ring.mean(axis=0)):
            continue
        (asphalt if mat == "pave_asphalt" else other).append((ring, mat))
    # Rounded inside corners where the route turns into another street (not where a house stands)
    from .trees import points_in_polygon
    fillets = []
    for ring in R.route_fillets(roads, getattr(region, "route", None)):
        inside = [points_in_polygon(ring, np.asarray(b, float)).any() or points_in_polygon(np.asarray(b, float), ring).any()
                  for b in building_rings if len(b) >= 3 and np.hypot(*(np.asarray(b, float).mean(axis=0) - ring.mean(axis=0))) < 40]
        if not any(inside):
            fillets.append(ring)
    asphalt += [(r, "pave_asphalt") for r in fillets]
    masks = asphalt_masks(ortho or {}, road_tiles, roads, index, list(building_rings),
                          [r for r, _ in asphalt], [r for r, _ in other], unpaved, av, rails, canopies, squares)
    paved = Paved(mesh, masks, [r for r, _ in asphalt])
    # Minor roads inside a paved area: the area is their surface (no second asphalt on top).
    hidden = 0
    for r in roads:
        r.paved = None
        if r.bridge or r.z is None or r.on_route or r.priority > 3:
            continue
        left = np.column_stack([-r.dirs()[:, 1], r.dirs()[:, 0]])
        on = paved.at(*r.pts.T) & paved.at(*(r.pts + left * r.hw * 0.8).T) & paved.at(*(r.pts - left * r.hw * 0.8).T)
        if on.any():
            r.paved = on
            hidden += int(on.sum())
    tris = 0
    for arrays in parallel.pmap_shared(_tile_paving, (ground, roads, index), list(masks.items())):
        tris += _append(mesh, "pave_asphalt", arrays)
    m2 = sum(float(m[MARGIN:MARGIN + N, MARGIN:MARGIN + N].sum()) for m in masks.values()) * CELL * CELL
    for ring, mat in other:
        tri = np.array([[ring[i], ring[j], ring[k]] for i, j, k in triangulate(ring)])
        if len(tri):
            tri = _subdivide(tri)
            tris += _add_polys(mesh, mat, list(tri), ground, roads, index, 4.0)
            m2 += abs(signed_area(ring))
    src = "aerial photo" if av is None else         f"cadastral survey on {len(av.covered & set(masks))} of {len(masks)} tiles, aerial photo elsewhere"
    log(f"Paved areas: {m2 / 1e4:.1f} ha ({len(asphalt) - len(fillets)} OSM asphalt areas + {src}, "
        f"{len(fillets)} rounded route corners, {len(other)} concrete/stone), "
        f"{tris} triangles; {hidden} m of driveways drawn by their area")
    return paved


WALL_STEP = 0.7     # m: ground this much above the paving edge gets a retaining wall
WALL_REACH = (0.3, 0.8, 1.4)    # m outwards where the ground beside an edge is sampled
DROP_REACH = (2.5, 3.5)         # m outwards where the foot of a drop below a paving edge is sampled
DROP_CLEAR = 2.4                # m outside such an edge where the terrain is lowered to that foot


def edge_walls(mesh: Mesh, tiles, roads, index, log=print, solids=None, water=None, feet=None) -> Mesh:
    """Walls along paving edges where the ground beside them is clearly higher (retaining wall, its top
    just above that ground) or clearly lower (the paving stands on a wall, terrain at its foot lowered;
    Escher-Wyss-Platz: the square 4 m above the land beside it). Without them the terrain grid ran in a
    sawtooth between the lowered vertices under the paving and the ground beside it.
    The paving outline is a 1 m lattice (marching squares): its edges are chained, smoothed and
    simplified first, so a wall runs straight instead of zigzagging with every lattice step.
    solids (SolidLines of the buildings and surveyed walls, see solid_lines): no wall of ours where one of
    them already stands along the edge (round B, Bern Bundesterrasse: our drop wall ran in and out of the
    surveyed terrace wall, a zig-zag band on its face, and the terrain dug out to the foot of the slope
    below left spikes)."""
    from . import validate, wallfoot
    _, ground = validate._tile_sampler(tiles)
    out = Mesh()
    moves = {}      # paving edge vertex (5 cm key) -> its place on the straight wall line
    tris = []
    for mat, part in mesh.parts.items():
        if mat.startswith("pave_") and part.indices:
            p = np.asarray(part.positions, float)
            tris.append(p[np.asarray(part.indices, int)])
    if not tris:
        return out
    t = np.concatenate(tris)
    key = np.round(t[:, :, :2] * 20).astype(np.int64)          # 5 cm
    ka = np.concatenate([key[:, k] for k in range(3)])
    kb = np.concatenate([key[:, (k + 1) % 3] for k in range(3)])
    swap = (ka[:, 0] > kb[:, 0]) | ((ka[:, 0] == kb[:, 0]) & (ka[:, 1] > kb[:, 1]))
    lo_k, hi_k = np.where(swap[:, None], kb, ka), np.where(swap[:, None], ka, kb)
    _, inv, cnt = np.unique(np.column_stack([lo_k, hi_k]), axis=0, return_inverse=True, return_counts=True)
    once = np.flatnonzero(cnt[inv.ravel()] == 1)
    # boundary edges, oriented with the paving on their LEFT (so loops run one way round)
    edges = []
    for e in once:
        k, n = divmod(int(e), len(t))
        pa, pb, pc = t[n, k], t[n, (k + 1) % 3], t[n, (k + 2) % 3]
        d = pb[:2] - pa[:2]
        if np.hypot(*d) < 0.05:
            continue
        if d[0] * (pc[1] - pa[1]) - d[1] * (pc[0] - pa[0]) < 0:
            pa, pb = pb, pa
        edges.append((pa, pb))
    start = {}
    for i, (pa, _) in enumerate(edges):
        start.setdefault(tuple(np.round(pa[:2] * 20).astype(np.int64)), []).append(i)
    used = np.zeros(len(edges), bool)
    chains = []
    for i0 in range(len(edges)):
        if used[i0]:
            continue
        chain, i = [], i0
        while i is not None and not used[i]:
            used[i] = True
            chain.append(i)
            nxt = [j for j in start.get(tuple(np.round(edges[i][1][:2] * 20).astype(np.int64)), []) if not used[j]]
            i = nxt[0] if nxt else None
        chains.append(chain)
    walls_up, drops = [], []
    for chain in chains:
        if len(chain) < 3:
            continue
        P = np.array([edges[i][0] for i in chain] + [edges[chain[-1]][1]])
        closed = np.hypot(*(P[0, :2] - P[-1, :2])) < 0.06
        S = _smooth_chain(P, closed, half=EDGE_SMOOTH)
        d = np.gradient(S[:, :2], axis=0)
        nrm = np.column_stack([d[:, 1], -d[:, 0]])               # paving on the left -> outward = right
        nrm /= np.maximum(np.hypot(nrm[:, 0], nrm[:, 1]), 1e-9)[:, None]
        kind = np.zeros(len(S), int)
        hgt = np.zeros(len(S))
        for v in range(len(S)):
            q, z = S[v, :2], S[v, 2]
            up = [ground(*(q + nrm[v] * r)) for r in WALL_REACH]
            dn = [ground(*(q + nrm[v] * r)) for r in DROP_REACH]
            up = [g for g in up if g is not None]
            dn = [g for g in dn if g is not None]
            if up and max(up) - z >= WALL_STEP:
                kind[v], hgt[v] = 1, max(up)
            elif dn and z - min(dn) >= WALL_STEP:
                kind[v], hgt[v] = -1, min(dn)
        for k, store in ((1, walls_up), (-1, drops)):
            for a, b in _runs(kind == k):
                seg = _drop_short(_simplify(S[a:b + 1], EDGE_TOL), SEG_MIN)
                idx = [a + int(np.argmin(np.hypot(*(S[a:b + 1, :2] - s[:2]).T))) for s in seg]
                if len(seg) >= 2 and np.sum(np.hypot(*np.diff(seg[:, :2], axis=0).T)) >= 3.0:
                    seg, hs = _line_tops(S, hgt, kind == k, seg, idx, k)
                    own = set()
                    for v in range(a, b + 1):
                        own.add(tuple(np.round(P[v, :2] * 20).astype(np.int64).tolist()))
                        q = _onto(seg[:, :2], P[v, :2])
                        if np.hypot(*(q - P[v, :2])) < SNAP_MAX:
                            moves[tuple(np.round(P[v, :2] * 20).astype(np.int64))] = q
                    if k == 1:
                        hs = _smooth_top(hs)                 # (no saw-tooth top along the run)
                    else:
                        seg = seg.copy()
                        seg[:, 2] = _smooth_top(seg[:, 2])   # (the coping follows the paving, smoothed)
                    store.append((seg, hs, own))
    # drop walls stand on the edge; up walls too. Roads: no wall across a carriageway
    built = 0.0
    if walls_up or drops:
        allpts = np.concatenate([s[:, :2] for s, _, _ in walls_up + drops])
        lo, hi = allpts.min(axis=0) - 2, allpts.max(axis=0) + 2
        pairs = list(index.near(lo[0], lo[1], hi[0], hi[1]))
    cw = validate.Carriageways(roads, inset=0.0) if (walls_up or drops) else None
    # out of town beside a road: a bank with a guard rail, no concrete (lone wall blocks, mountain road test)
    rural = [k for k, r in enumerate(roads) if r.z is not None and not r.tunnel and r.priority >= 2
             and (r.urban is None or not len(r.urban) or float(np.mean(r.urban)) < 0.5)]
    verge = validate.Carriageways(roads, rural, inset=-RURAL_NEAR) if (walls_up or drops) and rural else None
    if verge:
        def town(seg):
            return not verge.hits(seg[:, :2], seg[:, 2]).mean() > 0.4
        walls_up = [q for q in walls_up if town(q[0])]
        drops = [q for q in drops if town(q[0])]
    skipped = 0.0
    pav = wallfoot.Paving(mesh)
    for seg, hs, own in walls_up:
        for sub, hsub in _off_roads(seg, hs, cw, up=True, solids=solids):
            sub = wallfoot.level(pav, sub, cw, edge=own)
            built += _wall_run(out, sub, hsub, roads, pairs, up=True, feet=feet)
        skipped += _run_len(seg)
    pav.ease(cw)
    pav.write()
    for seg, hs, _ in drops:
        for sub, hsub in _off_roads(seg, hs, cw, up=False, solids=solids):
            built += _wall_run(out, sub, hsub, roads, pairs, up=False, tiles=tiles, ground=ground, water=water,
                               feet=feet)
        skipped += _run_len(seg)
    # the paving ends on the wall line instead of sticking out through the wall in 1 m lattice teeth
    for mat, part in mesh.parts.items():
        if moves and mat.startswith("pave_") and part.positions:
            for i, p in enumerate(part.positions):
                q = moves.get((int(round(p[0] * 20)), int(round(p[1] * 20))))
                if q is not None:
                    part.positions[i] = (float(q[0]), float(q[1]), p[2])
    if built:
        log(f"Paving: {built / 1000:.2f} km retaining walls at paving edges (up and down)"
            + (f", {max(skipped - built, 0.0) / 1000:.2f} km left to buildings / surveyed walls or roads" if solids else ""))
    return out


RURAL_NEAR = 5.0    # m beside a road outside built-up areas: no walls at paving edges
EDGE_SMOOTH = 3     # lattice points either side averaged along a paving edge before it carries a wall
EDGE_TOL = 0.45     # m: Douglas-Peucker tolerance of the wall line
SEG_MIN = 1.2       # m: shorter wall pieces are merged into their neighbours (no zig-zag footprint)
WALL_MIN = 4.5      # m: what is left of a wall between roads and houses must be this long (no lone stubs)
SOLID_NEAR = 1.6    # m: a paving edge this close to a building wall or a surveyed wall gets no wall of ours


BEHIND = 1.1        # m behind a cut wall where the terrain grid goes down with the road side
CROWN = 1.7         # m: width of such a wall's crown, over that strip
SNAP_MAX = 1.3      # m: a paving edge vertex moves at most this far onto the wall line


def _onto(line, p):
    """Nearest point to p on the polyline."""
    a, d = line[:-1], np.diff(line, axis=0)
    t = np.clip(((p - a) * d).sum(axis=1) / np.maximum((d * d).sum(axis=1), 1e-12), 0, 1)
    q = a + t[:, None] * d
    return q[np.argmin(np.hypot(*(q - p).T))]


def _run_len(seg):
    return float(np.sum(np.hypot(*np.diff(seg[:, :2], axis=0).T))) if len(seg) > 1 else 0.0


def _drop_short(P, min_len):
    """Polyline without inner vertices closer than min_len to the previous kept one (ends kept)."""
    if len(P) <= 2:
        return P
    keep = [0]
    for i in range(1, len(P) - 1):
        if np.hypot(*(P[i, :2] - P[keep[-1], :2])) >= min_len:
            keep.append(i)
    if len(keep) > 1 and np.hypot(*(P[-1, :2] - P[keep[-1], :2])) < min_len:
        keep.pop()
    keep.append(len(P) - 1)
    return P[keep]


POST_EVERY = 5.0     # m between two points of a wall's top line


def _line_tops(S, hgt, on, seg, idx, k):
    """Points every POST_EVERY m along the simplified wall line `seg` (its vertices are S[idx]) and the ground
    height hgt the wall follows there (k = 1: the highest beside each point, k = -1: the lowest), measured
    against the edge itself. Taken over the whole length of a long straight piece, a wall along a climbing
    street got the height of its highest place everywhere (3 m of concrete too much, mountain road test)."""
    out, hs = [], []
    n = len(seg)
    for m in range(n - 1):
        i0, i1 = idx[m], idx[m + 1]
        parts = max(1, int(np.ceil(np.hypot(*(seg[m + 1, :2] - seg[m, :2])) / POST_EVERY)))
        for j in range(parts + (m == n - 2)):
            f = j / parts
            i = int(round(i0 + f * (i1 - i0)))
            half = max(1, int(np.ceil(abs(i1 - i0) / parts)))
            lo, hi = max(0, i - half), min(len(S), i + half + 1)
            w = (hgt[lo:hi] - S[lo:hi, 2])[on[lo:hi]]
            p = seg[m].copy() if j == 0 else seg[m + 1].copy() if j == parts else seg[m] + f * (seg[m + 1] - seg[m])
            p[2] = S[i, 2]
            out.append(p)
            hs.append(S[i, 2] + ((w.max() if k == 1 else w.min()) if len(w) else hgt[i] - S[i, 2]))
    return np.array(out), np.array(hs)


def _smooth_top(h, half=1):
    """Wall top heights along a run: the highest within +-half vertices, then averaged (a cap along the run,
    no saw-tooth from one lattice point to the next)."""
    h = np.asarray(h, float)
    if len(h) < 3:
        return h.copy()
    n = len(h)
    up = np.array([h[max(0, k - half):k + half + 1].max() for k in range(n)])
    return np.array([up[max(0, k - half):k + half + 1].mean() for k in range(n)])


class SolidLines:
    """2D wall lines of buildings and surveyed walls (solid_lines) in a bucket grid: near(P, r)."""
    CELL = 8.0

    def __init__(self, lines):
        self.a = np.array([l[0] for l in lines], float).reshape(-1, 2)
        self.b = np.array([l[1] for l in lines], float).reshape(-1, 2)
        self.grid = {}
        lo, hi = np.minimum(self.a, self.b), np.maximum(self.a, self.b)
        for k in range(len(self.a)):
            for cx in range(int(lo[k, 0] // self.CELL), int(hi[k, 0] // self.CELL) + 1):
                for cy in range(int(lo[k, 1] // self.CELL), int(hi[k, 1] // self.CELL) + 1):
                    self.grid.setdefault((cx, cy), []).append(k)

    def __bool__(self):
        return bool(len(self.a))

    def near(self, P, r):
        """Per point (n, 2): is a wall line within r?"""
        P = np.asarray(P, float).reshape(-1, 2)
        out = np.zeros(len(P), bool)
        if not len(self.a):
            return out
        reach = int(np.ceil(r / self.CELL))
        for i, p in enumerate(P):
            cx, cy = int(p[0] // self.CELL), int(p[1] // self.CELL)
            ids = {k for dx in range(-reach, reach + 1) for dy in range(-reach, reach + 1)
                   for k in self.grid.get((cx + dx, cy + dy), ())}
            if not ids:
                continue
            ids = np.fromiter(ids, int)
            a, d = self.a[ids], self.b[ids] - self.a[ids]
            t = np.clip(((p - a) * d).sum(axis=1) / np.maximum((d * d).sum(axis=1), 1e-9), 0, 1)
            out[i] = bool((np.hypot(*(a + t[:, None] * d - p).T) < r).any())
        return out


def solid_lines(areas, min_height=1.0) -> SolidLines:
    """Wall lines of every building: the swissBUILDINGS3D walls (houses and the survey's big walls, "Mauer
    gross"), each reduced to its horizontal extent, moved with the house (push_buildings); OSM outlines for
    buildings without a 3D model."""
    lines = []
    for a in areas:
        if not a.outers or not a.tags.get("building"):
            continue
        b3 = getattr(a, "b3d", None)
        if b3 is None:
            ring = np.asarray(a.outers[0], float)
            lines += [(ring[k], ring[(k + 1) % len(ring)]) for k in range(len(ring))]
            continue
        shift = np.asarray(a.outers[0][0], float) - np.asarray(getattr(a, "orig", a.outers[0])[0], float)
        tri = [w for w in b3.walls if len(w) == 3]
        other = [np.asarray(w, float) for w in b3.walls if len(w) > 3]
        if tri:                      # (the survey's walls are triangles: vectorised)
            T = np.asarray(tri, float)
            tall = np.ptp(T[:, :, 2], axis=1) >= min_height
            T = T[tall]
            pairs = ((0, 1), (1, 2), (2, 0))
            L = np.stack([np.hypot(*(T[:, i, :2] - T[:, j, :2]).T) for i, j in pairs], axis=1)
            k = np.argmax(L, axis=1)
            ok = L[np.arange(len(T)), k] >= 0.3
            for (i, j), kk in zip(pairs, range(3)):
                m = ok & (k == kk)
                lines += list(zip(T[m, i, :2] + shift, T[m, j, :2] + shift))
        for w in other:
            if np.ptp(w[:, 2]) < min_height:
                continue
            xy = w[:, :2]
            dd = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
            i, j = np.unravel_index(int(np.argmax(dd)), dd.shape)
            if dd[i, j] >= 0.3:
                lines.append((xy[i] + shift, xy[j] + shift))
    if lines:            # (the survey's walls come as triangles: the same line many times)
        key = {}
        for p, q in lines:
            k = tuple(np.round(np.r_[p, q], 1)) if (p[0], p[1]) <= (q[0], q[1]) else tuple(np.round(np.r_[q, p], 1))
            key.setdefault(k, (p, q))
        lines = list(key.values())
    return SolidLines(lines)


def _smooth_chain(P, closed, half=2):
    """Moving average over 2*half+1 lattice points (ends kept for open chains)."""
    n = len(P) - 1 if closed else len(P)
    Q = P[:n]
    out = np.empty_like(Q)
    for i in range(n):
        if closed:
            idx = [(i + k) % n for k in range(-half, half + 1)]
        else:
            idx = [min(max(i + k, 0), n - 1) for k in range(-half, half + 1)]
        out[i] = Q[idx].mean(axis=0)
    if not closed:
        out[0], out[-1] = Q[0], Q[-1]
    else:
        out = np.vstack([out, out[:1]])
    return out


def _runs(mask, gap=1):
    """(first, last) index of runs of True, bridging gaps of up to `gap` False."""
    out, a, miss = [], None, 0
    for i, m in enumerate(mask):
        if m:
            if a is None:
                a = i
            last, miss = i, 0
        elif a is not None:
            miss += 1
            if miss > gap:
                out.append((a, last))
                a, miss = None, 0
    if a is not None:
        out.append((a, last))
    return out


def _simplify(P, tol):
    """Douglas-Peucker on xy."""
    if len(P) < 3:
        return P
    a, b = P[0, :2], P[-1, :2]
    d = b - a
    ln = np.hypot(*d)
    if ln < 1e-9:
        dist = np.hypot(*(P[:, :2] - a).T)
    else:
        dist = np.abs(d[0] * (P[:, 1] - a[1]) - d[1] * (P[:, 0] - a[0])) / ln
    k = int(np.argmax(dist))
    if dist[k] <= tol:
        return P[[0, -1]]
    return np.vstack([_simplify(P[:k + 1], tol)[:-1], _simplify(P[k:], tol)])


def _off_roads(seg, hs, cw, up, step=0.5, solids=None):
    """Split a wall run (vertices seg (n, 3), heights hs) where its body would stand in a carriageway at
    its own level: bridges, tunnels and side roads too (the ground road index has no bridges and the
    midpoint probe missed long pieces: walls stood across underpass mouths and a bridge deck in Zürich).
    solids: also where a building or surveyed wall stands along the run (SOLID_NEAR).
    Returns the [(seg, hs)] runs that keep off."""
    if (cw is None or not cw) and not solids or len(seg) < 2:
        return [(seg, hs)]
    rows = []
    for k in range(len(seg) - 1):
        n = max(1, int(np.ceil(np.hypot(*(seg[k + 1, :2] - seg[k, :2])) / step)))
        f = np.arange(n) / n
        rows.append(np.column_stack([seg[k] + f[:, None] * (seg[k + 1] - seg[k]), hs[k] + f * (hs[k + 1] - hs[k])]))
    rows.append(np.r_[seg[-1], hs[-1]][None])
    P = np.concatenate(rows)
    lo, hi = (P[:, 2] - 0.3, P[:, 3] + 0.12) if up else (P[:, 3] - 0.3, P[:, 2] + 0.15)
    bad = cw.hits(P[:, :2], np.minimum(lo, hi), np.maximum(lo, hi)) if cw is not None and cw \
        else np.zeros(len(P), bool)
    if solids:
        bad |= solids.near(P[:, :2], SOLID_NEAR)
    if not bad.any():
        return [(seg, hs)]
    out = []
    for run in R._runs(~bad):
        if run.stop - run.start < 2:
            continue
        q = _simplify(P[run], 0.01)          # (back to the original vertices + the cut ends)
        if np.sum(np.hypot(*np.diff(q[:, :2], axis=0).T)) >= WALL_MIN:
            out.append((q[:, :3], q[:, 3]))
    return out


def _body(out, a0, b0, a1, b1, ba, bb, za, zb, n, u0, u1, cap_a, cap_b):
    """Back and ends of a wall (a0 -> b0 its front, a1 -> b1 its back, n from front to back): a solid body, no
    sheet of paper (user feedback)."""
    m = "irl_concrete"
    out.add_quad(m, [(*b1, bb), (*a1, ba), (*a1, za), (*b1, zb)], (n[0], n[1], 0.0),
                 [(u1, bb / 2.5), (u0, ba / 2.5), (u0, za / 2.5), (u1, zb / 2.5)])
    t = (b0 - a0) / max(float(np.hypot(*(b0 - a0))), 1e-9)
    w = float(np.hypot(*(a1 - a0))) / 2.5
    for on, p, q, lo, hi, sg in ((cap_a, a0, a1, ba, za, -1.0), (cap_b, b0, b1, bb, zb, 1.0)):
        if on:
            out.add_quad(m, [(*p, lo), (*q, lo), (*q, hi), (*p, hi)], (t[0] * sg, t[1] * sg, 0.0),
                         [(0, lo / 2.5), (w, lo / 2.5), (w, hi / 2.5), (0, hi / 2.5)])


PARAPET = ((1.6, 2.2), (0.15, 0.85))    # height of a drop wall above the paving for the depth of the drop (m)


def parapet(depth) -> np.ndarray:
    """Height of a drop wall above the paving at its points: a kerb at a small step, a parapet a car cannot
    climb where it is deep; a shallow place between two deep ones gets no dip."""
    h = np.interp(np.nan_to_num(np.asarray(depth, float)), *PARAPET)
    return np.pad(h, 1, mode="edge")[np.arange(len(h))[:, None] + np.arange(3)].max(axis=1) if len(h) else h


def _wall_run(out, seg, hs, roads, pairs, up, tiles=None, ground=None, crown=0.25, water=None,
              feet=None) -> float:
    """feet: list that takes the faces for wallfoot.cut."""
    built = 0.0
    mids = (seg[1:, :2] + seg[:-1, :2]) / 2
    d = np.diff(seg[:, :2], axis=0)
    ln = np.hypot(d[:, 0], d[:, 1])
    nrm = np.column_stack([d[:, 1], -d[:, 0]]) / np.maximum(ln, 1e-9)[:, None]     # outward
    probe = mids + nrm * (0.8 if up else -0.8)
    on_road = R.within_carriageway(roads, pairs, probe, 0.3) if pairs else np.zeros(len(mids), bool)
    by_tile = {(tl.i, tl.j): tl for tl in tiles} if tiles else {}
    there = ~on_road & (ln >= 0.05)
    for r in R._runs(there):
        if ln[r].sum() < WALL_MIN:
            there[r] = False
    # the wall's back follows its bends (mitred, at most twice its depth)
    back = np.vstack([nrm[:1], nrm[:-1] + nrm[1:], nrm[-1:]]) if len(nrm) else np.zeros((0, 2))
    back /= np.maximum(np.hypot(*back.T), 1e-6)[:, None]
    lean = (back * np.vstack([nrm, nrm[-1:]])).sum(axis=1) if len(nrm) else np.zeros(0)
    back /= np.clip(lean, 0.5, 1.0)[:, None]

    def caps(k):
        """Is the wall open at its start, at its end?"""
        return k == 0 or not there[k - 1], k == len(there) - 1 or not there[k + 1]
    s0 = 0.0
    over = parapet(seg[:, 2] - np.asarray(hs, float)) if not up else None
    for k in range(len(seg) - 1):
        if ln[k] < 0.05:
            continue
        a, b, n = seg[k], seg[k + 1], nrm[k]
        if not there[k]:
            s0 += ln[k]
            continue
        u0, u1 = s0 / 2.5, (s0 + ln[k]) / 2.5
        s0 += ln[k]
        if up:
            o = n * 0.02
            za, zb = hs[k] + 0.12, hs[k + 1] + 0.12
            ba, bb = a[2] - 0.3, b[2] - 0.3
            a0, b0 = a[:2] + o, b[:2] + o
            out.add_quad("irl_concrete", [(*a0, ba), (*b0, bb), (*b0, zb), (*a0, za)], (-n[0], -n[1], 0.0),
                         [(u0, ba / 2.5), (u1, bb / 2.5), (u1, zb / 2.5), (u0, za / 2.5)])
            a1, b1 = a0 + back[k] * crown, b0 + back[k + 1] * crown
            out.add_quad("irl_concrete", [(*a0, za), (*b0, zb), (*b1, zb), (*a1, za)], (0.0, 0.0, 1.0),
                         [(u0, 0), (u1, 0), (u1, crown / 2.5), (u0, crown / 2.5)])
            _body(out, a0, b0, a1, b1, ba, bb, za, zb, n, u0, u1, *caps(k))
            if feet is not None:
                feet.append((a0, b0, -n, a[2] - 0.05, b[2] - 0.05, float(za), float(zb)))
        else:
            foot = min(hs[k], hs[k + 1])
            wet = None
            if water is not None:      # a quay: the wall stands in the water, no strip of bank before it
                for far in (DROP_CLEAR + 0.5, DROP_CLEAR + 1.5, DROP_CLEAR + 2.5):
                    wl = [water.level_at(*(a[:2] + (b[:2] - a[:2]) * f + n * far)) for f in (0.1, 0.5, 0.9)]
                    if sum(v is not None for v in wl) >= 2:
                        wet = min(v for v in wl if v is not None) - 0.5
                        foot = min(foot, wet)
                        break
            _lower_beside(by_tile, a[:2], b[:2], n, foot, None if wet is not None else ground,
                          clear=far + 0.4 if wet is not None else DROP_CLEAR)
            o = n * 0.02
            a0, b0 = a[:2] + o, b[:2] + o
            za, zb = a[2] + float(over[k]), b[2] + float(over[k + 1])
            out.add_quad("irl_concrete", [(*b0, foot - 0.3), (*a0, foot - 0.3), (*a0, za), (*b0, zb)], (n[0], n[1], 0.0),
                         [(u1, (foot - 0.3) / 2.5), (u0, (foot - 0.3) / 2.5), (u0, za / 2.5), (u1, zb / 2.5)])
            a1, b1 = a0 - back[k] * 0.25, b0 - back[k + 1] * 0.25
            _body(out, a0, b0, a1, b1, foot - 0.3, foot - 0.3, za, zb, -n, u0, u1, *caps(k))
            if feet is not None:
                g = [ground(*(p + n * 0.6)) if ground is not None else None for p in (a[:2], b[:2])]
                feet.append((a0, b0, n, *(min(z[2] - 0.05, foot if h is None or wet is not None else max(foot, h))
                                          for z, h in zip((a, b), g))))
            out.add_quad("irl_concrete", [(*a1, za), (*b1, zb), (*b0, zb), (*a0, za)], (0.0, 0.0, 1.0),
                         [(u0, 0), (u1, 0), (u1, 0.1), (u0, 0.1)])
        built += ln[k]
    return built


def _lower_beside(by_tile, a2, b2, nrm, foot, ground=None, clear=DROP_CLEAR):
    """Terrain within DROP_CLEAR outside a drop wall goes down (no sawtooth in front of it): to the
    outside ground's own slope carried on up to the wall, or to the foot where that is not known. A flat
    trench down to the lowest ground of a hillside below a terrace had a cliff at its outer rim (spikes,
    round B Bern): the ramp meets the untouched ground at DROP_CLEAR + 0.5 m."""
    d = b2 - a2
    ln = float(np.hypot(*d))
    if ln < 1e-6:
        return
    ramp = None
    if ground is not None:
        far0, far1 = DROP_CLEAR + 0.5, DROP_CLEAR + 1.5
        rows = []
        for s_ in (0.0, 0.5, 1.0):
            g0, g1 = ground(*(a2 + d * s_ + nrm * far0)), ground(*(a2 + d * s_ + nrm * far1))
            if g0 is None or g1 is None:
                rows = None
                break
            rows.append((g0, float(np.clip(g0 - g1, 0.0, RAMP_MAX))))
        if rows:
            ramp = np.array(rows)
    lo = np.minimum(a2, b2) - clear - 1
    hi = np.maximum(a2, b2) + clear + 1
    for i in range(int(np.floor(lo[0] / TILE)), int(np.floor(hi[0] / TILE)) + 1):
        for j in range(int(np.floor(lo[1] / TILE)), int(np.floor(hi[1] / TILE)) + 1):
            t = by_tile.get((i, j))
            if t is None:
                continue
            P = t.positions
            m = (P[:, 0] >= lo[0]) & (P[:, 0] <= hi[0]) & (P[:, 1] >= lo[1]) & (P[:, 1] <= hi[1])
            if not m.any():
                continue
            q = P[m, :2] - a2
            s = np.clip(q @ d / (ln * ln), 0, 1)
            off = q - s[:, None] * d
            out_ = off @ nrm
            if ramp is not None:
                g0 = np.interp(s, (0.0, 0.5, 1.0), ramp[:, 0])
                k = np.interp(s, (0.0, 0.5, 1.0), ramp[:, 1])
                target = np.maximum(g0 + k * (DROP_CLEAR + 0.5 - np.maximum(out_, 0.0)), foot)
            else:
                target = np.full(len(s), foot)
            # (1.5 m inwards too, hidden under the paving: the grid triangle from the paving's level down
            # to the foot stuck out through the wall in spikes)
            sel = (out_ > -1.5) & (np.hypot(off[:, 0], off[:, 1]) < clear) & (P[m, 2] > target)
            if sel.any():
                P[np.flatnonzero(m)[sel], 2] = target[sel]


RAMP_MAX = 1.5      # m per m: steepest outside slope carried up to a drop wall


# -- retaining walls along roads in a cut --------------------------------------------------------
CUT_STEP = 1.2            # ground this much above the road beside it makes a cut wall
CUT_REACH = (0.5, 4.5)    # m beyond the carriageway edge where the rise is looked for
CUT_NEAR_PORTAL = 60.0    # m from a tunnel portal: cut walls also outside built-up areas
CUT_MIN = 4.0             # m: shorter runs get no wall


def cut_walls(tiles, roads, index, log=print, solids=None, feet=None) -> Mesh:
    """Concrete retaining walls where a road runs in a cut (in towns and at tunnel approaches): the
    terrain grid made a torn sawtooth "rock" face between the flattened road strip and the ground
    beside it (Zürich, Hardturm tunnel). The wall stands where the rise begins, its top just above the
    ground behind it; the terrain between the road and the wall goes down to the road."""
    from . import validate
    _, ground = validate._tile_sampler(tiles)
    by_tile = {(tl.i, tl.j): tl for tl in tiles}
    portals = []
    for r in roads:
        if getattr(r, "tunnel", False) and r.z is not None and len(r.pts) >= 2:
            portals += [r.pts[0], r.pts[-1]]          # (underpasses too: Zürich Bullingerstrasse, round B)
    portals = np.asarray(portals, float).reshape(-1, 2)
    runs = []
    offs = np.arange(CUT_REACH[0], CUT_REACH[1] + 1e-6, 0.5)
    for r in roads:
        if r.z is None or r.bridge or getattr(r, "tunnel", False) or len(r.pts) < 3 or r.priority < 2:
            continue
        P = np.asarray(r.pts, float)
        n = len(P)
        zone = np.asarray(r.urban, bool) if r.urban is not None and len(r.urban) == n else np.zeros(n, bool)
        if len(portals):
            dp = np.min(np.hypot(P[:, None, 0] - portals[None, :, 0], P[:, None, 1] - portals[None, :, 1]), axis=1)
            zone |= dp < CUT_NEAR_PORTAL
        if not zone.any():
            continue
        d = r.dirs()
        left = np.column_stack([-d[:, 1], d[:, 0]])
        drawn = R.drawn(r) if hasattr(R, "drawn") else np.ones(n, bool)
        for sg in (1.0, -1.0):
            o = np.full(n, np.nan)
            top = np.zeros(n)
            for i in np.flatnonzero(zone & drawn):
                for off in offs:
                    q = P[i] + left[i] * sg * (r.hw + off)
                    g = ground(*q)
                    if g is not None and g - r.z[i] >= CUT_STEP:
                        hs = [ground(*(P[i] + left[i] * sg * (r.hw + off + e))) for e in (0.0, 0.7, 1.5)]
                        o[i] = r.hw + max(off - 0.4, 0.2)
                        top[i] = max(h for h in hs if h is not None)
                        break
            ok = np.isfinite(o)
            for a, b in _runs(ok, gap=1):
                seg_i = np.arange(a, b + 1)
                seg_i = seg_i[ok[seg_i]]
                if len(seg_i) < 2:
                    continue
                oo = np.array([np.median(o[seg_i][max(0, k - 2):k + 3]) for k in range(len(seg_i))])
                if len(oo) > 4:                    # (found in steps of half a metre: the wall ran in a zigzag)
                    oo = np.maximum(R.smooth_1d(oo, 2.5), r.hw + 0.2)
                S = np.column_stack([P[seg_i] + left[seg_i] * (sg * oo)[:, None], r.z[seg_i]])
                if np.sum(np.hypot(*np.diff(S[:, :2], axis=0).T)) < CUT_MIN:
                    continue
                hs = top[seg_i]
                if sg > 0:                         # the road on the LEFT of the run (like paving edges)
                    S, hs = S[::-1], hs[::-1]
                keep = _simplify(np.column_stack([S, np.arange(len(S))]), 0.25)
                idx = keep[:, 3].astype(int)
                line, hk = _line_tops(S, hs, np.ones(len(S), bool), S[idx], idx, 1)
                runs.append((line, _smooth_top(hk), float(min(6.0, oo.mean()))))
    out = Mesh()
    if not runs:
        return out
    allpts = np.concatenate([s[:, :2] for s, _, _ in runs])
    lo, hi = allpts.min(axis=0) - 2, allpts.max(axis=0) + 2
    pairs = list(index.near(lo[0], lo[1], hi[0], hi[1]))
    built = 0.0
    cw = validate.Carriageways(roads, inset=0.0)
    for seg, hs, reach in runs:
        _clear_cut(by_tile, seg, reach)
        for sub, hsub in _off_roads(seg, hs, cw, up=True, solids=solids):
            built += _wall_run(out, sub, hsub, roads, pairs, up=True, crown=CROWN, feet=feet)
    if built:
        log(f"Roads: {built / 1000:.2f} km retaining walls along cuts")
    return out


def _clear_cut(by_tile, seg, reach=6.0):
    """Terrain on the road side of a cut wall (up to `reach`, and BEHIND the line as far as a grid
    triangle reaches through the wall) goes down
    to the road height of the wall's foot: no sawtooth spikes stand in front of the wall."""
    for k in range(len(seg) - 1):
        a2, b2 = seg[k, :2], seg[k + 1, :2]
        d = b2 - a2
        ln = float(np.hypot(*d))
        if ln < 0.05:
            continue
        nrm = np.array([d[1], -d[0]]) / ln                       # outward (into the hill)
        lo = np.minimum(a2, b2) - reach - 1
        hi = np.maximum(a2, b2) + reach + 1
        for i in range(int(np.floor(lo[0] / TILE)), int(np.floor(hi[0] / TILE)) + 1):
            for j in range(int(np.floor(lo[1] / TILE)), int(np.floor(hi[1] / TILE)) + 1):
                t = by_tile.get((i, j))
                if t is None:
                    continue
                P = t.positions
                m = (P[:, 0] >= lo[0]) & (P[:, 0] <= hi[0]) & (P[:, 1] >= lo[1]) & (P[:, 1] <= hi[1])
                if not m.any():
                    continue
                q = P[m, :2] - a2
                s = q @ d / (ln * ln)
                side = q @ nrm
                foot = seg[k, 2] + np.clip(s, 0, 1) * (seg[k + 1, 2] - seg[k, 2])
                sel = (s >= 0) & (s <= 1) & (side < BEHIND) & (side > -reach) & (P[m, 2] > foot + 0.05)
                if sel.any():
                    ids = np.flatnonzero(m)[sel]
                    P[ids, 2] = foot[sel] - 0.05
