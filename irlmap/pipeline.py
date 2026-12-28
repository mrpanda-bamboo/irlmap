"""Build pipeline: real-world data -> engine-neutral Scene -> Assetto Corsa track.

Quality is always maximal: swissALTI3D 0.5 m, SWISSIMAGE 12.5 cm next to
roads and 25 cm elsewhere, 1 m terrain mesh along roads. Every build runs the
automatic road checks in scene/validate.py.
"""

from __future__ import annotations

import hashlib
import re
import threading
import time
import unicodedata
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field

import numpy as np
from PIL import Image, ImageDraw

from . import eta, net, parallel, routing
from .geo import TILE, Frame, Region, corridor_region, square_region
from .mesh import Mesh
from .scene import barriers as barriers_mod
from .scene import buildings as buildings_mod
from .scene import farland
from .scene import signage as signage_mod
from .scene import railways as railways_mod
from .scene import paved as paved_mod
from .scene import roadside as roadside_mod
from .scene import rocks as rocks_mod
from .scene import roads as roads_mod
from .scene import terrain as terrain_mod
from .scene import trees as trees_mod
from .scene import tunnels as tunnels_mod
from .scene import validate
from .sources import buildings3d, cadastre, imagery, osm
from .sources.elevation import DemStore

MAX_AREA_M = 4096
MAX_ROUTE_KM = 30
ORTHO_NEAR = (28, 1024)   # WMTS level and texture size for tiles with roads (12.5 cm/px)
ORTHO_FAR = (27, 512)     # elsewhere (25 cm/px)


@dataclass
class BuildRequest:
    title: str
    mode: str                                   # "area" | "route"
    center: tuple | None = None                 # (lat, lon) for area maps
    size_m: int = 2048
    waypoints: list = field(default_factory=list)   # [(lat, lon), ...] for road maps
    corridor_m: int = 250

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Spawn:
    x: float
    y: float
    z: float
    dx: float
    dy: float


@dataclass
class Scene:
    title: str
    description: str
    region: Region
    roads: list
    terrain: list
    ortho: dict
    building_chunks: dict
    bridges: object
    trees: object
    spawn: Spawn
    route: np.ndarray | None
    route_length: float
    preview: Image.Image | None
    credits: list
    built: str
    checks: dict = field(default_factory=dict)
    request: dict = field(default_factory=dict)
    route_wgs84: list = field(default_factory=list)
    paved: object = None
    roadside: object = None
    far: list = field(default_factory=list)      # distant land blocks (scene/farland.py)
    signage: object = None                        # traffic infrastructure mesh (scene/signage.py)
    traffic: dict = field(default_factory=dict)   # traffic light cycle config (data/irlmap_traffic.json)
    place_names: list = field(default_factory=list)   # rows of the place-sign atlas
    slots: list = field(default_factory=list)     # extra start/pit places behind the spawn (AI cars, traffic)
    laps: list = field(default_factory=list)      # area tracks: city laps (citylap.Loop), the first is timed
    lanes: list = field(default_factory=list)     # traffic lanes [(name, ai bytes, lane dict)] (ailine.traffic_lanes)
    pumps: list = field(default_factory=list)     # fuel pumps (x, y, z) for refuelling (data/irlmap_fuel.json)
    fuel_bays: list = field(default_factory=list)   # marked bays beside the pumps (x, y, z, dx, dy) (scene/fuelbays.py)
    water: object = None                          # river / lake surface mesh (scene/water.py)
    lines: list = field(default_factory=list)     # driven lines [(points, speed)] (scene/smooth.py)
    smooth: object = None                         # height changes of the last pass (scene/smooth.py)


class Cancelled(Exception):
    pass


class Control:
    """Pause / cancel switch shared between a running build and the launcher."""

    def __init__(self):
        self._run = threading.Event()
        self._run.set()
        self.cancelled = False

    def pause(self):
        self._run.clear()

    def resume(self):
        self._run.set()

    def cancel(self):
        self.cancelled = True
        self._run.set()

    @property
    def paused(self) -> bool:
        return not self._run.is_set()

    def check(self):
        self._run.wait()
        parallel.wait_for_game(lambda: self.cancelled)      # (never build while Assetto Corsa runs)
        if self.cancelled:
            raise Cancelled()


def slugify(text: str) -> str:
    s = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    if not s:      # no latin letters at all (e.g. only symbols): a stable name from the text itself
        s = "map_" + hashlib.blake2b(text.encode("utf-8"), digest_size=4).hexdigest()
    return ("irl_" + s)[:48].rstrip("_")


class Progress(eta.Progress):
    """Overall fraction, time left and the pause/cancel checkpoint (see eta.py)."""


def _region_for(req: BuildRequest, log, prog):
    if req.mode == "route":
        prog("route", 0.1, "Computing route")
        r = routing.route(req.waypoints, log)
        if r["length_m"] > MAX_ROUTE_KM * 1000:
            raise routing.RouteError(f"Route is {r['length_m'] / 1000:.1f} km long, maximum is {MAX_ROUTE_KM} km.")
        coords = np.array(r["coords"])
        mid = coords[len(coords) // 2]
        frame = Frame.around(float(mid[0]), float(mid[1]))
        x, y = frame.to_local(coords[:, 0], coords[:, 1])
        line = roads_mod.resample(np.column_stack([x, y]), 2.0)
        region = corridor_region(frame, line, req.corridor_m)
        log(f"Route: {r['length_m'] / 1000:.1f} km, corridor ±{req.corridor_m} m, {len(region.tiles)} tiles")
        if hasattr(prog, "set_size"):
            prog.set_size(len(region.tiles))
        return region, set(r["way_ids"]), r["length_m"], r["coords"]
    size = min(int(req.size_m), MAX_AREA_M)
    region = square_region(req.center[0], req.center[1], size)
    log(f"Area: {size / 1000:.1f} × {size / 1000:.1f} km, {len(region.tiles)} tiles")
    if hasattr(prog, "set_size"):
        prog.set_size(len(region.tiles))
    return region, set(), 0.0, []


def _ortho(region, road_tiles, log, prog):
    jobs = {t: (ORTHO_NEAR if t in road_tiles else ORTHO_FAR) for t in region.tiles}
    urls = sorted({u for (i, j), (z, _) in jobs.items() for u in imagery.urls_for(region.frame, i, j, z)})
    log(f"Aerial imagery: {len(urls)} SWISSIMAGE tiles (12.5 cm near roads, 25 cm elsewhere)")
    net.fetch_many(urls, workers=24, suffix=".jpg", allow_404=True, gate=prog.control.check,
                   progress=lambda d, t: prog("ortho", 0.85 * d / t, f"Aerial imagery {d}/{t}"))
    out = {}

    def make(t):
        prog.control.check()
        z, px = jobs[t]
        out[t] = imagery.tile_image(region.frame, t[0], t[1], px, z, imagery.PAD)

    with ThreadPoolExecutor(8) as pool:
        for k, _ in enumerate(pool.map(make, sorted(jobs))):
            if k % 16 == 0:
                prog("ortho", 0.85 + 0.15 * k / len(jobs), "Stitching aerial imagery")
    return out


def _lap_spawn(lap):
    """On the city lap, right-hand lane, LEAD m before its start line."""
    p, q = lap.xy[0], lap.xy[4]
    r = min(lap.roads, key=lambda o: float(np.hypot(*(o.pts - p).T).min()))
    i = int(np.hypot(*(r.pts - p).T).argmin())
    t = (q - p) / max(float(np.linalg.norm(q - p)), 1e-9)
    lane = 0.0 if r.oneway else r.width / 4
    x, y = p + np.array([t[1], -t[0]]) * lane
    return Spawn(float(x), float(y), float(r.z[i]), float(t[0]), float(t[1]))


def _spawn(roads, region, route):
    if route is not None:
        target, ahead = route[0], route[min(len(route) - 1, 10)]
        cand = [r for r in roads if r.on_route and not r.bridge] or [r for r in roads if not r.bridge]
    else:
        x0, y0, x1, y1 = region.bounds
        target = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        ahead = None
        cand = [r for r in roads if not r.bridge and r.surface == "asphalt" and len(r.pts) > 20]
    best = None
    for r in cand:
        d = np.linalg.norm(r.pts - target, axis=1)
        i = int(np.clip(d.argmin(), 3, len(r.pts) - 4))
        score = d[i] - (0 if route is not None else 40 * r.priority)
        if best is None or score < best[0]:
            best = (score, r, i)
    if best is None:
        return Spawn(float(target[0]), float(target[1]), 0.0, 0.0, 1.0)
    _, r, i = best
    t = r.pts[i + 3] - r.pts[i - 3]
    t /= np.linalg.norm(t)
    if ahead is not None and np.dot(ahead - r.pts[i], t) < 0:
        t = -t
    right = np.array([t[1], -t[0]])
    lane = 0.0 if r.oneway else r.width / 4
    p = r.pts[i] + right * lane
    return Spawn(float(p[0]), float(p[1]), float(r.z[i]), float(t[0]), float(t[1]))


SLOTS = 20         # start/pit places (AC needs one per car: AI opponents or traffic, the app moves
                   # traffic cars onto their lanes right after the start)
SLOT_GAP = 9.0     # metres between places, one behind the other in the right lane


def _slots(roads, spawn, n=SLOTS, gap=SLOT_GAP):
    """Places behind the spawn along its road (in the driving lane), for AI cars. Where the road ends
    behind the start they continue ahead of it, past the player."""
    if spawn is None:
        return []
    p0 = np.array([spawn.x, spawn.y])
    t0 = np.array([spawn.dx, spawn.dy])
    best = None
    for r in roads:
        if r.z is None or r.bridge or len(r.pts) < 4:
            continue
        d = np.linalg.norm(r.pts - p0, axis=1)
        i = int(d.argmin())
        if d[i] < r.hw + 1.0 and (best is None or d[i] < best[0]):
            best = (d[i], r, i)
    if best is None:
        return []
    _, r, i = best
    tan = r.dirs()
    sign = 1 if float(tan[i] @ t0) >= 0 else -1       # +1: road runs the way we drive
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(r.pts, axis=0), axis=1))]
    lane = 0.0 if r.oneway else r.width / 4
    wants, ahead = [], 1
    for k in range(1, n + 1):
        w_ = s[i] - sign * k * gap
        if not 0 <= w_ <= s[-1]:
            w_ = s[i] + sign * ahead * gap
            ahead += 1
        if 0 <= w_ <= s[-1]:
            wants.append(w_)
    out = []
    for want in wants:
        j = int(np.clip(np.searchsorted(s, want), 1, len(s) - 1))
        f = (want - s[j - 1]) / max(s[j] - s[j - 1], 1e-9)
        q = r.pts[j - 1] + f * (r.pts[j] - r.pts[j - 1])
        dvec = tan[j] * sign
        right = np.array([dvec[1], -dvec[0]])
        q = q + right * lane
        z = float(r.z[j - 1] + f * (r.z[j] - r.z[j - 1]))
        out.append(Spawn(float(q[0]), float(q[1]), z, float(dvec[0]), float(dvec[1])))
    return out


def _preview(region, ortho, roads, route, size=(1600, 900), margin=0.04):
    """16:9 aerial overview fitted into the frame; the area outside the region stays transparent."""
    x0, y0, x1, y1 = region.bounds
    W, H = size
    k = min(W * (1 - 2 * margin) / (x1 - x0), H * (1 - 2 * margin) / (y1 - y0))
    ox, oy = (W - (x1 - x0) * k) / 2, (H - (y1 - y0) * k) / 2
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    tp = max(1, int(round(TILE * k)) + 1)
    for (i, j), im in sorted(ortho.items(), key=lambda kv: kv[0]):     # (fixed order: tiles overlap 1 px)
        b = im.width * imagery.PAD          # cut off the neighbour border
        img.paste(im.resize((tp, tp), Image.LANCZOS, box=(b, b, im.width - b, im.height - b)),
                  (int(ox + (i * TILE - x0) * k), int(oy + (y1 - (j + 1) * TILE) * k)))
    if route is not None:
        d = ImageDraw.Draw(img)
        xy = [(ox + (x - x0) * k, oy + (y1 - y) * k) for x, y in route[::3]]
        d.line(xy, fill=(255, 255, 255, 255), width=max(6, int(W / 180)), joint="curve")
        d.line(xy, fill=(10, 132, 255, 255), width=max(3, int(W / 330)), joint="curve")
    return img


def _simplify(coords, keep=600):
    if not coords:
        return []
    step = max(1, len(coords) // keep)
    pts = list(coords[::step])
    if pts[-1] != coords[-1]:
        pts.append(coords[-1])
    return [[round(a, 6), round(b, 6)] for a, b in pts]


def _house_rings(areas):
    """Footprints of the houses (not of roofs on posts: the ground under those is open)."""
    return [a.outers[0] for a in areas if "building" in a.tags and a.outers and not buildings_mod.open_roof(a)]


def road_stage(region, route_ways, log, prog):
    """Source data and the finished roads (widths, profiles, level cuts, checks): also what tools/road_lab.py
    runs, so road work can be tried out without a whole build."""
    prog("dem", 0.0, "Elevation model swissALTI3D 0.5 m")
    dem = DemStore(region.frame, region.wgs84_bbox(margin=200), log)
    keys = set()
    for (i, j) in region.tiles:
        keys.update(dem.km_tiles_for(i * TILE - 10, j * TILE - 10, (i + 1) * TILE + 10, (j + 1) * TILE + 10))
    log(f"Elevation: {len(keys)} swissALTI3D tiles of 1 km (0.5 m)")
    dem.prefetch(sorted(keys), progress=lambda d, t: prog("dem", 0.6 * d / t, f"Elevation model {d}/{t}"),
                 gate=prog.control.check)
    dsm = DemStore(region.frame, region.wgs84_bbox(margin=200), log, cache_tiles=6,
                   collection="ch.swisstopo.swisssurface3d-raster")
    dsm.prefetch(sorted(keys), progress=lambda d, t: prog("dem", 0.6 + 0.4 * d / t, f"Surface model {d}/{t}"),
                 gate=prog.control.check)

    prog("osm", 0.1, "OpenStreetMap: roads, buildings, forest")
    data = osm.load_region(region, log)
    prog("osm", 0.6, "swissBUILDINGS3D: real building shapes")
    b3d = buildings3d.load(region, log)
    if b3d:
        buildings3d.merge(data.areas, b3d, log)
    n_sh = barriers_mod.drop_stop_huts(data.areas, data.nodes)
    if n_sh:
        log(f"Bus stops: {n_sh} small shelter buildings replaced by the generated shelter")

    railways_mod.settle_tracks(data.ways, dem, log)
    from .scene import bridges as bridges_mod
    bridges_mod.reach_ground(data.ways, dem, log)
    prog("roads", 0.1, "Roads: profiles and junctions")
    roads = roads_mod.build(data.ways, region, route_ways)
    # surveyed carriageway widths (AV Strasse_Weg) before anything is fitted to the widths
    av0 = cadastre.land_cover(region, terrain_mod.road_tiles(region, roads_mod.SegmentIndex(roads)),
                              log, gate=prog.control.check)
    if av0 is not None:
        n_av = roads_mod.av_widths(roads, av0.polys.get("Strasse_Weg", []))
        log(f"Roads: {sum(r.width_src == 'av' for r in roads)} pieces with the surveyed width "
            f"(cadastral survey), {n_av} changed")
    rings = _house_rings(data.areas)
    from .scene import squares as squares_mod
    places = squares_mod.find(av0, rings)
    if places:                      # (roads, ground and paving all follow the levelled model)
        dem = squares_mod.Levelled(dem, places)
        log(f"Squares: {len(dem.squares)} found, ground levelled")
    n_mk = roads_mod.mark_bus_streets(roads, data.nodes)
    if n_mk:
        log(f"Roads: {n_mk} pieces of town streets with bus stops get a centre line")
    narrowed = roads_mod.fit_widths(roads, rings)
    unified = roads_mod.unify_widths(roads)      # after narrowing: one width per street again
    # real (surveyed) houses do not stand in roads: the road is narrowed / shifted, a driveway that ends in
    # a house stops at its wall (second pass: narrowing of the trimmed ways)
    fitted = roads_mod.fit_surveyed(roads, data.areas)
    fitted += roads_mod.fit_surveyed(roads, data.areas)
    log(f"Roads: {fitted} pieces fitted between the walls of the houses beside them")
    # built-up areas first: the superelevation in profiles() depends on the legal speed (50/80)
    roads_mod.mark_urban(roads, rings)
    index = roads_mod.profiles(roads, dem, log, deck=dsm.sample,
                               rail_bridges=railways_mod.bridge_lines(data.ways))
    n_fl = roads_mod.clip_flares(roads, data.areas)      # (junction rounding never into a house)
    if n_fl:
        log(f"Roads: junction rounding cut back at {n_fl} points where a house stands")
    if av0 is not None:   # traffic islands in a road drawn as one way: room on both sides
        n_isl = roads_mod.island_room(roads, av0.polys.get("Verkehrsinsel", []), roads_mod.islands(roads))
        log(f"Roads: {n_isl} traffic islands given room (the carriageway widens around them)")
    log(f"Roads: {unified} pieces set to the width of their street")
    moved, dropped = roads_mod.push_buildings(data.areas, roads, index)
    log(f"Roads fitted to buildings: {narrowed} narrowed, {moved} buildings moved off the road, {dropped} removed")
    # Footprints as they are now (some were moved off the road): paving, sidewalks and trees use these.
    rings = _house_rings(data.areas)
    built_km = roads_mod.mark_urban(roads, rings)
    log(f"Roads: {built_km:.1f} km in built-up areas (50 km/h unless signed otherwise)")
    report = validate.Report()
    report.notes.append(f"{narrowed} roads narrowed, {moved} buildings moved, {dropped} removed")
    validate.repair_profiles(roads, report)
    roads_mod.trim_loose_ends(roads, index, log)
    # roads side by side at two levels: both end at the line between them (retaining wall there)
    roads_mod.settle_sides(roads, index, log)
    roads_mod.level_cuts(roads, log)
    signage_mod.mark_crossings(roads, index, data.nodes)      # (no line through a zebra)
    prog("roads", 0.8, "Roads: checking junctions and route")
    validate.check_junctions(roads, index, report)
    validate.check_route(region.route, roads, index, report)
    validate.check_overlaps(roads, index, report)
    validate.check_cover(roads, index, report)
    return dem, dsm, data, av0, roads, index, rings, report


KERBS = ("sw_curb", "sw_walk", "rs_island", "rs_island_lawn")      # raised: no wheel of ours on them
FLAT_KIT = KERBS + ("rs_verge", "rs_gravel")


def build(req: BuildRequest, log=print, progress=None, control: Control | None = None) -> Scene:
    t0 = time.time()
    prog = progress if isinstance(progress, Progress) else Progress(progress, control)
    region, route_ways, route_len, route_coords = _region_for(req, log, prog)

    dem, dsm, data, av0, roads, index, rings, report = road_stage(region, route_ways, log, prog)
    validate.check_clearance(roads, report)
    from .scene import tracks as tracks_mod
    if av0 is not None:
        over = validate.Carriageways(roads, [k for k, r in enumerate(roads) if r.bridge and not r.tunnel and r.z is not None])
        data.ways = tracks_mod.classify(data.ways, av0.polys, log=log, over=(
            lambda p: over.hits(p, np.full(len(p), -1e6), np.full(len(p), 1e6))) if over else None)
    hf = terrain_mod.HeightField(dem, roads, index)
    road_tiles = terrain_mod.road_tiles(region, index)

    ortho = _ortho(region, road_tiles, log, prog)
    av = cadastre.land_cover(region, road_tiles, log, gate=prog.control.check)
    if av is not None:
        log(f"Cadastral survey: {sum(len(v) for v in av.polys.values())} land cover areas "
            f"({av.count('Strasse_Weg')} streets, {av.count('uebrige_befestigte')} other paved), "
            f"{len(av.covered)} of {len(road_tiles)} tiles covered")

    from .sources import buildings3d as b3d_mod
    n_piers = b3d_mod.bridge_piers(data.areas, roads, dem)
    if n_piers:
        log(f"Buildings: {n_piers} bridge piers in the building model built as plain concrete")
    from .scene import water as water_mod
    water = water_mod.Water(data.areas, region, dem, av, log)
    hf.water = water if water.ok else None
    fine = terrain_mod.fine_tiles(region, index, road_tiles)
    log(f"Terrain grid: {len(fine)} tiles at 1 m, {len(region.tiles) - len(fine)} at 2 m")
    tiles = terrain_mod.build_tiles(region, hf, fine,
                                    progress=lambda d, t: prog("terrain", d / t, f"Terrain {d}/{t}"))
    from .scene import passages
    passages.mark(data.areas, roads, log)
    tunnels_mod.raise_terrain(tiles, roads)   # (the hill stays over the tubes, before the road clearing)
    prog("terrain", 1.0, "Checking the ground under the roads")
    validate.check_ground(tiles, roads, index, report)
    roads_mod.level_ground(tiles, roads)      # (the ground beside a level wall followed the upper road)
    railways_mod.level_tracks(tiles, data.ways, dem, roads, log)
    # Nothing on the main roads: terrain (also at bridge ends, which are not flattened) under them.
    report.cleared += validate.clear_tiles(tiles, roads, margin=0.4, gap=0.05)
    validate._grade_stats(roads, report)
    _, ground_at = validate._tile_sampler(tiles)
    paved = paved_mod.build(data.areas, region, roads, index, ground_at, ortho, road_tiles, rings, log, av=av,
                            rails=railways_mod.heavy_lines(data.ways),
                            canopies=[a.outers[0] for a in data.areas if "building" in a.tags and a.outers
                                      and buildings_mod.open_roof(a) and len(a.outers[0]) >= 3],
                            squares=getattr(dem, "squares", ()))
    from .scene import squares as squares_mod
    photo = dict(ortho)          # (the preview picture keeps the roofs)
    squares_mod.floors(ortho, rings, log)
    if getattr(dem, "squares", None):
        squares_mod.paint(ortho, dem.squares, log)
    before = {mat: np.asarray(part.positions, float) for mat, part in paved.mesh.parts.items()}
    report.cleared += validate.clear_mesh(paved.mesh, roads, margin=0.3, gap=0.02)
    n_low = paved_mod.drop_lowered(paved.mesh, before) + paved_mod.drop_cliffs(paved.mesh)
    n_wall = roads_mod.off_level_walls(paved.mesh, roads)
    if n_wall:
        log(f"Paving: {n_wall} triangles reaching through a wall between two levels left out")
    if n_low:
        log(f"Paving: {n_low} triangles standing upright between two levels left out")
    # terrain stays under paving (and its triangles under the main roads, see clear_edges)
    report.cleared += validate.clear_tiles(tiles, roads, margin=0.4, gap=0.05,
                                           pave=validate.PaveCap(paved.mesh, gap=0.04), every=True)
    solids = paved_mod.solid_lines(data.areas)      # (no wall of ours along a house or a surveyed wall)
    feet = []
    from .scene import ramps
    edge_walls = paved_mod.edge_walls(paved.mesh, tiles, roads, index, log, solids=solids, feet=feet,
                                      water=water if water.ok else None)   # (lowers terrain at drops)
    edge_walls.extend(paved_mod.cut_walls(tiles, roads, index, log, solids=solids, feet=feet))          # (lowers terrain in cuts)
    # (the paving went down at the foot of walls: the ground under it once more)
    report.cleared += validate.clear_tiles(tiles, roads, margin=0.4, gap=0.05,
                                           pave=validate.PaveCap(paved.mesh, gap=0.04), every=True)
    tunnels_mod.portal_wings(tiles, roads, log)                                # (structures() builds them)
    passages.clear_ground(tiles, roads)
    validate.lod_tiles(tiles, roads, pave=validate.PaveCap(paved.mesh, gap=0.15))
    prog("terrain", 1.0, "Distant land")
    far = farland.build(region, ground_at, log, gate=prog.control.check)
    roadside = roadside_mod.build(roads, index, ground_at, rings, paved, log, osm_ways=data.ways)
    # map-edge blocks stand across roads on purpose: kept apart until after the walls check below
    closures = barriers_mod.edge_closures(roads, region, log)
    roadside.extend(rocks_mod.build(tiles, roads, index, region.route, paved, log))
    roadside.extend(edge_walls)
    if av is not None:
        railways_mod.yard_ground(ortho, av.polys.get("Bahn", []), railways_mod.heavy_lines(data.ways), log)
    rail_bridges = Mesh()     # (viaducts stand over roads: not cleared under them like the rest)
    pave_drawn = signage_mod.DrawnSurface(None, None, meshes=[paved.mesh])
    net = tracks_mod.Network(data.ways, ground_at, tracks_mod.Surfaces(signage_mod._drawn(roads, index), pave_drawn), dsm.sample)
    if railways_mod.cut_banks(tiles, net, roads, log, ground_at):
        _, ground_at = validate._tile_sampler(tiles)
    from .scene import railportals
    rail_portals = railportals.build(data.ways, net, ground_at, log)
    roadside.extend(rail_portals)
    roadside.extend(railways_mod.build(data.ways, roads, index, ground_at, log, pave=pave_drawn, viaducts=rail_bridges, net=net))
    from .scene import tram as tram_mod
    tram_rails, tram_slabs, tram_tops = tram_mod.build(data.ways, roads, index, ground_at, paved.mesh, log=log, net=net,
                                                      plates=(tram_decks := []))
    roadside.extend(tram_rails)
    rail_bridges.extend(tram_slabs)
    pumps = []
    houses = [a.outers[0] for a in data.areas
              if "building" in a.tags and a.tags.get("building") != "roof" and a.outers]
    roofs3d = [(np.asarray(r, float)[:, :2], float(np.mean(np.asarray(r)[:, 2]))) for a in data.areas
               if getattr(a, "b3d", None) is not None for r in a.b3d.roofs
               if len(r) >= 3 and np.ptp(np.asarray(r)[:, 2]) < 0.3]
    roadside.extend(barriers_mod.build(data.ways, data.nodes, roads, index, ground_at, log, areas=data.areas,
                                       pumps=pumps, houses=houses, roofs3d=roofs3d,
                                       built_walls=ramps.triangles(edge_walls), paved_at=paved.at, paving=pave_drawn))
    report.cleared += validate.clear_mesh(roadside, roads, margin=-0.05, gap=0.02,
                                          skip=("rs_island", "rs_paint", "rl_steel", "rl_head", "rl_tram", "bw_wall", "bw_hedge",
                                                "bw_fence", "bw_glass", "bw_hydrant"))
    n_up = paved_mod.drop_cliffs(roadside, lambda n: n.startswith("sw_"))
    if n_up:
        log(f"Roadside: {n_up} footway and kerb triangles standing upright between two levels left out")
    from .scene import decks as decks_mod
    for names, gap, most in ((("sw_walk", "sw_curb"), 0.01, 0.3), (("rl_ballast", "rl_slope"), 0.04, 0.8)):
        over = Mesh()
        over.parts = {n: p for n, p in roadside.parts.items() if n in names}
        if not over.is_empty():
            over = signage_mod.DrawnSurface(None, None, meshes=[over])
            n_low = sum(decks_mod.settle(p, lambda q, z: over.height(q, near=z), gap, most) for p in paved.mesh.parts.values())
            log(f"Paving: {n_low} points lowered under {'footways' if names[0] == 'sw_walk' else 'the ballast of railways'}")
    roadside.extend(rail_bridges)
    # the last lips and hand-wide gaps between the drivable surfaces: asphalt wedges (before the paint)
    from .scene import pockets as pockets_mod
    drawn = signage_mod._drawn(roads, index)          # (the ribbons as they are written)
    tunnels_mod.clear_tubes(list(paved.mesh.parts.values()), roads, log, what="paving")
    built = ramps.surface(drawn.meshes)
    ballast = ramps.triangles(roadside, lambda n: n == "rl_ballast")       # (rails vanished in the ground for a few metres)
    n_low = validate.clear_drawn(tiles, np.concatenate([built[ramps.flat(built, 2.5)], ballast.reshape(-1, 3, 3)]))     # (also where an edge folds down to the next road)
    log(f"Terrain: {n_low} points lying on the built carriageways and tracks lowered under them")
    ground_t = [np.asarray(t.positions, float)[np.asarray(t.indices, int).reshape(-1, 3)] for t in tiles if len(t.indices)]
    kit = ramps.triangles(roadside, lambda n: n in FLAT_KIT)
    raised = np.concatenate([kit, ramps.triangles(roads_mod.level_walls(roads)), ramps.triangles(edge_walls),
                             ramps.triangles(roadside, lambda n: n not in FLAT_KIT)])
    patch, holes, m2 = pockets_mod.fill(road_tiles, ramps.surface(drawn.meshes, [paved.mesh]),
                                        np.concatenate(ground_t), raised)
    ramps.add(paved.mesh, patch)
    log(f"Roads: {holes} small holes in the asphalt closed ({m2:.0f} m²)")
    wedge = ramps.wedges(ramps.surface(drawn.meshes, [paved.mesh]), ground_t + [kit],
                         np.concatenate([ramps.triangles(roads_mod.level_walls(roads)),
                                         ramps.triangles(roadside, lambda n: n.startswith(validate.WALL_ROADSIDE))]))
    ramps.add(paved.mesh, wedge)
    log(f"Roads: {len(wedge)} wedge triangles close lips and gaps between carriageways and squares")
    # the bridges first: poles, stops and wires are placed on and under what really stands there
    from .scene import bridges as bridges_mod, guardrails
    bridges = roads_mod.bridge_structures(
        roads, lambda x, y: float(dem.sample(np.array([x]), np.array([y]))[0]), index,
        rails=bridges_mod.rail_lines(data.ways), log=log, beside=paved.mesh, steel=(steel := guardrails.Decks()),
        strips=tram_decks)
    from .scene import overhead
    flat_kit = ramps.triangles(roadside, lambda n: n in KERBS)
    signage_mod.GROUND = ground_at
    signage_mod.SPACE = overhead.Space(
        [ramps.surface(drawn.meshes), ramps.triangles(tram_tops)],
        [ramps.triangles(paved.mesh), flat_kit, ramps.triangles(rail_bridges), ramps.triangles(bridges)],
        [p for mat in ("rl_head", "rl_tram") if mat in roadside.parts for p in roadside.parts[mat].positions])
    signs, traffic, place_names = signage_mod.build(roads, index, ground_at, data.nodes, av, rings, paved,
                                                    data.places, log, areas=data.areas)
    from .scene import railinfra       # (after the signs: masts keep off their poles)
    rail_kit = railinfra.build(data.ways, data.areas, [roadside], roads, index, ground_at, rings, dsm=dsm.sample, log=log,
                               nodes=data.nodes, signs=signs)
    roadside.extend(rail_kit)
    signage_mod.SPACE = signage_mod.GROUND = None
    log(validate.summary(report))

    prog("objects", 0.1, "Buildings")
    chunks, footprints = buildings_mod.build_all(data.areas, dem, dsm, region, roads, index, log=log)
    lining, walkways = passages.build(chunks, roads, log)      # (streets through a house)
    # (every carriageway: house steps and shutters stood up to 2 m into village lanes)
    every = validate.drivable(roads)
    cut = sum(validate.cut_mesh(mesh, roads, margin=0.2, offset=off, prefix="irl_d_", which=every)
              for mesh, off in chunks.values())
    if cut:
        log(f"Buildings: {cut} detail triangles reaching into a carriageway dropped")
    prog("objects", 0.5, "Trees")
    rows = [w.pts for w in data.ways if w.tags.get("natural") == "tree_row"]
    # (with bridge decks: trees grew from the stream bed through a bridge)
    known = np.concatenate([np.asarray(data.trees, float).reshape(-1, 2)] + [np.asarray(r, float) for r in rows]) \
        if (len(data.trees) or rows) else np.zeros((0, 2))
    measured = trees_mod.from_surface(dem, dsm, region, data.areas, [f[0] for f in footprints], known, log=log)
    trees = trees_mod.place(data.areas, data.trees, rows, region, roads, roads_mod.SegmentIndex(roads, bridges=True), hf,
                            [f[0] for f in footprints], log=log, measured=measured)
    trees = trees_mod.drop(trees, paved.at(trees.pos[:, 0], trees.pos[:, 1]), "on paved areas", log)
    trees = trees_mod.drop(trees, railways_mod.near_tracks(data.ways, trees.pos[:, :2]), "on railway tracks", log)
    # (against the building meshes as built: OSM / ground-polygon footprints are often metres off)
    houses = trees_mod.BuildingMask(chunks.values(), margin=1.5)
    if water.ok:
        trees = trees_mod.drop(trees, water.inside(trees.pos[:, 0], trees.pos[:, 1]), "in the water", log)
    trees = trees_mod.drop(trees, houses.inside(trees.pos[:, :2]), "inside or against buildings", log)
    trees = trees_mod.settle(trees, tiles, log)

    route = region.route
    laps = []
    if route is None:                  # an area: a timed lap over its main streets, also the traffic lanes
        from .scene import citylap
        try:
            laps = citylap.find(region, roads, log)
        except Exception as e:         # (the router's own download failed: the area is still drivable)
            log(f"City lap: not available ({e})")
    spawn = _lap_spawn(laps[0]) if laps else _spawn(roads, region, route)
    desc = (f"Road {route_len / 1000:.1f} km" if route is not None else f"Area {region.area_km2:.1f} km²")
    credits = ["Elevation swissALTI3D, aerial imagery SWISSIMAGE © swisstopo",
               "Roads, buildings, land use © OpenStreetMap contributors (ODbL)"]
    log(f"Scene ready after {time.time() - t0:.0f} s")
    grid, cell = roadside_mod._building_grid(rings)
    guardrails.build(roadside, roads, index, ground_at, osm=roadside.osm_rails, decks=steel, on_paved=paved.at,
                     near_house=lambda q: np.isfinite(roadside_mod._nearest_building(q, grid, cell, 1.5)), log=log)
    stone = bridges_mod.stone_roads(roads)
    walk = Mesh()
    walk.parts = {n: p for n, p in roadside.parts.items() if n == "sw_walk"}
    laid = [drawn, signage_mod.DrawnSurface(None, None, meshes=[paved.mesh, walk])]
    n_wings = guardrails.wings(bridges, roads, index, ground_at, lambda bi, side: (
        bridges_mod.STONE_PARAPET if bi in stone else
        guardrails.EDGE_BEAM if bridges_mod.steel_edge(roads[bi], side) else
        None if (getattr(roads[bi], "walks", None) or {}).get(side) else roads_mod.PARAPET[1]),
        asphalt=lambda q, z: np.fmax(*(s.height(q, near=z) for s in laid)))
    log(f"Bridges: {n_wings} wing walls carry the road edges from the abutments to the banks")
    from .scene import deckgaps
    ramps.add(paved.mesh, ramps.triangles(bridges, lambda n: n == "pave_asphalt"))       # (joints between two decks)
    bridges.parts.pop("pave_asphalt", None)
    ramps.add(paved.mesh, deckgaps.close(
        roads, ramps.surface(drawn.meshes, [paved.mesh]),
        np.concatenate(ground_t + [kit]),
        [p for m in (bridges, roadside) for mat, p in m.parts.items() if mat in ("irl_concrete", "rs_rail", "rs_metal")], log))
    bridges.extend(tunnels_mod.structures(roads, ground_at, log, pave=tunnels_mod.paving_over(ramps.triangles(paved.mesh))))
    # Hard rule on the collision meshes as built: no house, wall, rail, portal or pier in a carriageway
    # (bridges and tunnels at their own level); what is left is cut out and counted in the report.
    validate.walls_in_roads([(roadside, (0.0, 0.0), "roadside"), (bridges, (0.0, 0.0), "bridges")]
                            + [(mesh, off, "buildings") for mesh, off in chunks.values()], roads, report, log)
    guardrails.guard_drops(roadside, roads, [ramps.surface(drawn.meshes, [paved.mesh]), kit] + ground_t,
                           [ramps.triangles(roadside, lambda n: n.startswith(validate.WALL_ROADSIDE)),
                            ramps.triangles(bridges), ramps.triangles(roads_mod.level_walls(roads))]
                           + [ramps.triangles(m, lambda n: not n.startswith("irl_d_")) + [*off, 0.0]
                              for m, off in chunks.values()], log)
    roadside.extend(closures)
    roadside.extend(tunnels_mod.floors(roads))
    roadside.extend(walkways)
    bridges.extend(lining)
    # level walls stand ON the line where two roads at different levels were cut (Road.cut), inside
    # both nominal carriageways: added after the wall rule, which measures the uncut widths
    bridges.extend(roads_mod.level_walls(roads))
    scene = Scene(req.title, f"{desc} · real-world data · irlmap", region, roads, tiles, ortho, chunks, bridges, trees,
                  spawn, route, route_len, _preview(region, photo, roads, route), credits,
                  time.strftime("%Y-%m-%d %H:%M"), report.as_dict(), req.as_dict(), _simplify(route_coords),
                  paved.mesh, roadside, far, signs, traffic, place_names, _slots(roads, spawn))
    scene.water = water.mesh() if water.ok else None
    if scene.water is not None:
        n_wet = water_mod.off_roads(scene.water, roads)
        if n_wet:
            log(f"Water: {n_wet} triangles standing over the level of a street left out")
    tunnels_mod.clear_tubes(tiles, roads, log)
    hill, caps = tunnels_mod.hill_caps(tiles, roads, log)
    bridges.extend(hill)
    if caps:
        scene.trees = trees_mod.settle(trees_mod.drop(
            trees, tunnels_mod.in_caps(caps, trees.pos[:, :2], 3.0), "on the edge of a portal", log), tiles, log)
    roadside.extend(tunnels_mod.mouth_floors(tiles, roads, caps))
    from .scene import wallfoot
    wallfoot.cut(tiles, feet, log, held=lambda xy: tunnels_mod.on_caps(caps, xy))
    gone, total = validate.hide_covered(tiles, paved.mesh)
    log(f"Terrain: {gone} of {total} triangles lie under paving and are left out ({100 * gone / max(total, 1):.0f} %)")
    # ideal line on the road meshes as they are written (signage keeps them: the same ribbons)
    from .export import ailine
    drawn = signage_mod._drawn(roads, index)
    free = ailine.Obstacles(
        [ramps.surface(drawn.meshes, [paved.mesh])] + ground_t,
        [ramps.triangles(roadside, lambda n: n in KERBS), ramps.triangles(signs, lambda n: n in KERBS)],
        [ramps.triangles(roadside, lambda n: n.startswith(validate.WALL_ROADSIDE)), ramps.triangles(bridges)]
        + [ramps.triangles(m, lambda n: not n.startswith("irl_d_")) + [*off, 0.0] for m, off in chunks.values()])
    scene.laps = laps
    if laps:
        scene.ai = ailine.build(roads, laps[0].xy, surface=drawn, only=laps[0].roads, free=free)
    else:
        scene.ai = ailine.build(roads, route, surface=drawn, free=free)
    scene.lanes = ailine.traffic_lanes(roads, route, surface=drawn, traffic=scene.traffic, loops=laps, free=free)
    scene.pumps = pumps
    # what still throws a car on the finished surface is eased, and every mesh follows
    from .scene import smooth as smooth_mod
    scene.smooth = smooth_mod.plan(ramps.surface(drawn.meshes, [paved.mesh]), smooth_mod.lines_of(scene.ai, scene.lanes), log)
    if scene.smooth.fields:
        for t in tiles:
            t.positions = scene.smooth.apply(t.positions).astype(np.asarray(t.positions).dtype)
            for name in ("lod", "mid"):
                q = getattr(t, name)
                if q is not None:
                    setattr(t, name, (scene.smooth.apply(q[0]).astype(np.asarray(q[0]).dtype), *q[1:]))
        for m in (paved.mesh, roadside, signs, bridges):
            if m is not None:
                scene.smooth.mesh(m)
        scene.ai, scene.lanes = smooth_mod.move_lines(scene.smooth, scene.ai, scene.lanes)
    if laps:          # an area: its streets as a graph, for start and finish set later in the launcher
        from . import network
        flat = signage_mod.DrawnSurface(roads, index, meshes=[*drawn.meshes, paved.mesh])
        scene.net = network.build(roads, lambda xy, z: scene.smooth.apply(
            np.column_stack([xy, flat.height(xy, near=z)]))[:, 2])
    scene.lines = smooth_mod.lines_of(scene.ai, scene.lanes)
    n_up = 0
    for t in tiles:
        t.positions, k = smooth_mod.clear_ground(t.positions, t.indices, scene.lines)
        n_up += k
    for m, want in ((roadside, ("rl_ballast", "rl_slope")), (paved.mesh, ())):
        for mat, part in m.parts.items():
            if mat.startswith(want):
                q, k = smooth_mod.clear_ground(part.positions, part.indices, scene.lines)
                if k:
                    part.positions, n_up = [tuple(v) for v in q.tolist()], n_up + k
    if n_up:
        log(f"Terrain: {n_up} triangles standing in a driven line lowered under the road")
    for m, off in chunks.values():
        smooth_mod.lift_eaves(m, scene.lines, off)
    n_low = sum(smooth_mod.clear_details(m, scene.lines, off) for m, off in chunks.values())
    if n_low:
        log(f"Buildings: {n_low} detail triangles low over a driven line dropped")
    from .scene import solid
    around = [ramps.surface(drawn.meshes), ramps.triangles(roadside), ramps.triangles(bridges),
              *(np.asarray(t.positions, float)[np.asarray(t.indices if getattr(t, "shown", None) is None else t.shown, int).reshape(-1, 3)]
                for t in tiles if len(t.indices))]
    scene.skirts = solid.skirts(paved.mesh, around, log, decks=np.concatenate(
        [ramps.triangles(bridges, lambda n: not n.startswith("irl_tunnel")), ramps.triangles(rail_bridges)]))
    tunnels_mod.clear_tubes(list(scene.skirts.parts.values()), roads, log, what="apron")
    from .scene import closed
    ground = around + [ramps.triangles(m) for m in (paved.mesh, rail_bridges) if m is not None]
    closed.feet_down(chunks, np.concatenate([g for g in ground if len(g)]),
                     lambda q: validate.over_lane(roads, q, every), log)
    if scene.water is not None:
        closed.stand_in_water(chunks, np.concatenate([g for g in ground if len(g)]), ramps.triangles(scene.water), log,
                              bridge=ramps.triangles(bridges))
    n_cut = overhead.clip_wires(roadside, np.concatenate([np.zeros((0, 3, 3))] + [
        ramps.triangles(m, lambda n: not n.startswith("irl_d_")) + [*off, 0.0] for m, off in chunks.values()]
        + [ramps.triangles(bridges), ramps.triangles(rail_bridges), ramps.triangles(rail_portals)]))
    if n_cut:
        log(f"Overhead lines: {n_cut} wires end at the wall they met")
    from .scene import plugs
    whole = around + [ramps.triangles(m) for m in (paved.mesh, rail_bridges, signs) if m is not None] \
        + [ramps.triangles(m) + [*off, 0.0] for m, off in chunks.values()]
    plugs.close(scene.skirts, np.concatenate([t for t in whole if len(t)]),
                np.concatenate([around[0], ramps.triangles(paved.mesh)]), log)
    from .scene import paint
    not_paint = lambda n: not n.startswith(paint.PAINT)
    if pumps and signs is not None:
        from .scene import fuelbays
        flat_t = np.concatenate([t for t in [ramps.triangles(m) for m in drawn.meshes] + [ramps.triangles(paved.mesh)]
                                 + around[3:] if len(t)])
        stand = np.concatenate([t for t in [ramps.triangles(m, not_paint) for m in (roadside, signs, bridges)]
                                + [ramps.triangles(m) + [*off, 0.0] for m, off in chunks.values()] if len(t)])
        bay_mesh, scene.fuel_bays = fuelbays.build(pumps, flat_t, stand, log)
        signs.extend(bay_mesh)
    report.paint_cut, report.paint_left = paint.clean([m for m in (signs, roadside) if m is not None], np.concatenate(
        [t for t in [ramps.triangles(m) for m in drawn.meshes]
         + [ramps.triangles(m, not_paint) for m in (paved.mesh, roadside, signs, bridges, rail_bridges, scene.skirts) if m is not None]
         + around[3:] if len(t)]), log)
    scene.checks = report.as_dict()
    return scene


def _swap_in(stage: Path, track_dir: Path):
    """Replace track_dir by the finished stage folder (same drive: renames)."""
    import shutil
    from . import course as course_mod
    if track_dir.exists():
        try:
            course_mod.carry_custom(track_dir, stage)     # keep the user's own start/finish
        except Exception:
            pass
        shots = track_dir / "irlmap_shots.json"           # photo-tour spots (planned once or made by hand)
        if shots.exists() and not (stage / shots.name).exists():
            shutil.copy2(shots, stage / shots.name)
    old = stage.parent / (track_dir.name + ".old")
    if old.exists():
        shutil.rmtree(old, ignore_errors=True)
    if track_dir.exists():
        track_dir.rename(old)
    try:
        stage.rename(track_dir)
    except OSError:
        if old.exists() and not track_dir.exists():
            old.rename(track_dir)       # (put the old track back, the new one stays in staging)
        raise
    if old.exists():
        shutil.rmtree(old, ignore_errors=True)


def build_track(req: BuildRequest, tracks_dir, log=print, progress=None, control: Control | None = None):
    from .export import assetto
    from . import parallel
    prog = progress if isinstance(progress, Progress) else Progress(progress, control)
    if threading.current_thread() is threading.main_thread():
        parallel.lower_priority()       # CLI / tools: the whole process (the launcher stays responsive itself)
    try:
        scene = build(req, log, prog)
        track_dir = Path(tracks_dir) / slugify(req.title)
        prog("export", 0.0, "Writing Assetto Corsa track")
        # Written into a staging folder first and swapped in when complete: a crash or cancel during the
        # export used to leave a half-written track (2026-12-14: PC off mid-export, objects.kn5 missing).
        stage = Path(tracks_dir).parent / "irlmap_staging" / track_dir.name
        assetto.export(scene, stage, progress=lambda f: prog("export", f, "Writing track (compressing textures)"),
                       log=log)
        _swap_in(stage, track_dir)
    finally:
        parallel.shutdown()             # the workers hold the build's data in memory
    prog("export", 1.0, "Done")
    return track_dir, scene
