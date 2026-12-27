"""OpenStreetMap vector data via the Overpass API (roads, buildings, land cover, trees)."""

from __future__ import annotations

import json
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field

import numpy as np

from .. import net
from ..geo import TILE, Frame, Region, polyline_distance

HEDGE_S = 6.0
OVERPASS_ROUNDS = 3            # all mirrors failed: ask them all again after a pause
OVERPASS_WAIT = (15.0, 45.0)
OVERPASS_MIRRORS = [
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]

FEATURES = """
  way["highway"]{f};
  way["building"]{f};
  relation["building"]["type"="multipolygon"]{f};
  way["landuse"]{f};
  relation["landuse"]["type"="multipolygon"]{f};
  way["natural"]{f};
  relation["natural"]["type"="multipolygon"]{f};
  way["leisure"~"park|pitch|golf_course|garden"]{f};
  way["amenity"~"^(parking|parking_space|fuel)$"]{f};
  way["waterway"]{f};
  way["barrier"~"guard_rail|wall|fence|hedge|retaining_wall|handrail"]{f};
  way["railway"~"rail|tram|light_rail|narrow_gauge"]{f};
  node["natural"="tree"]{f};
  node["highway"~"^(traffic_signals|crossing|give_way|stop|street_lamp|bus_stop)$"]{f};
  node["crossing"]{f};
  node["emergency"="fire_hydrant"]{f};
  node["amenity"="fuel"]{f};
  node["place"~"^(city|town|village|suburb|hamlet)$"]{f};
"""

# asked for on their own: the big query's cached answers stay valid
STATION_FEATURES = """
  way["railway"="platform"]{f};
  relation["railway"="platform"]{f};
  way["public_transport"="platform"]{f};
  relation["public_transport"="platform"]["type"="multipolygon"]{f};
"""


TRAM_FEATURES = """
  node["railway"="tram_stop"]{f};
  node["public_transport"="stop_position"]["tram"="yes"]{f};
"""


@dataclass
class Way:
    id: int
    tags: dict
    pts: np.ndarray  # (k, 2) local metres


@dataclass
class Area:
    id: int
    tags: dict
    outers: list = field(default_factory=list)  # list of (k, 2) arrays
    inners: list = field(default_factory=list)


@dataclass
class OsmData:
    ways: list
    areas: list
    trees: np.ndarray  # (k, 2)
    nodes: list = field(default_factory=list)    # [(id, tags, xy)]: traffic signals, crossings, signs ...
    places: list = field(default_factory=list)   # [(name, xy)]: villages and towns (place-name signs)


AREA_KEYS = ("building", "landuse", "natural", "leisure", "amenity", "area")
LINEAR_NATURAL = {"tree_row", "coastline", "cliff", "ridge", "arete"}


def overpass(query: str, log=print) -> dict:
    """Hedged query: ask the fastest known mirror, add the next one every few seconds, first valid answer wins."""
    payload = {"data": query}
    for url in OVERPASS_MIRRORS:  # any mirror's cached answer will do
        path = net.cache_path(url + "|[]|" + repr(payload), ".json")
        if path.exists():
            try:
                return json.loads(path.read_bytes())
            except ValueError:            # (a mirror's error page cached as the answer)
                path.unlink(missing_ok=True)

    def ask(url):
        # (mirrors with a broken database answer HTTP 200 with an HTML error page: not JSON, retried
        # and never cached; a busy mirror answers 504 at once, so it gets a second try)
        data = json.loads(net.fetch(url, data=payload, suffix=".json", retries=2, timeout=300,
                                    validate=lambda b: b.lstrip()[:1] == b"{"))
        if data.get("remark") and not data.get("elements"):
            raise RuntimeError(data["remark"][:200])
        return url, data

    errors = []
    for attempt in range(OVERPASS_ROUNDS):
        if attempt:
            log(f"OpenStreetMap servers busy ({errors[-1]}); trying again in {OVERPASS_WAIT[attempt - 1]:.0f} s")
            time.sleep(OVERPASS_WAIT[attempt - 1])
        pool = ThreadPoolExecutor(len(OVERPASS_MIRRORS))
        pending, queue = set(), list(OVERPASS_MIRRORS)
        try:
            while queue or pending:
                if queue:
                    pending.add(pool.submit(ask, queue.pop(0)))
                done, pending = wait(pending, timeout=HEDGE_S if queue else None, return_when=FIRST_COMPLETED)
                for f in done:
                    try:
                        url, data = f.result()
                    except Exception as exc:
                        errors.append(exc)
                        continue
                    OVERPASS_MIRRORS.remove(url)
                    OVERPASS_MIRRORS.insert(0, url)
                    return data
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
    raise RuntimeError(f"OpenStreetMap servers unreachable: {errors[-1] if errors else '?'}")


def _join_rings(segments):
    """Join open way segments that share end points into closed rings."""
    segs = [list(s) for s in segments if len(s) >= 2]
    rings = []
    while segs:
        ring = segs.pop(0)
        changed = True
        while ring[0] != ring[-1] and changed:
            changed = False
            for i, s in enumerate(segs):
                if s[0] == ring[-1]:
                    ring += s[1:]
                elif s[-1] == ring[-1]:
                    ring += s[::-1][1:]
                elif s[-1] == ring[0]:
                    ring = s + ring[1:]
                elif s[0] == ring[0]:
                    ring = s[::-1] + ring[1:]
                else:
                    continue
                segs.pop(i)
                changed = True
                break
        if ring[0] == ring[-1] and len(ring) >= 4:
            rings.append(ring)
    return rings


def parse(data: dict, frame: Frame) -> OsmData:
    def local(geom):
        lat = np.array([g[0] for g in geom])
        lon = np.array([g[1] for g in geom])
        x, y = frame.to_local(lat, lon)
        return np.column_stack([x, y])

    ways, areas, trees, nodes, places = [], [], [], [], []
    for el in data.get("elements", []):
        tags = el.get("tags", {})
        t = el["type"]
        if t == "node":
            x, y = frame.to_local(el["lat"], el["lon"])
            if tags.get("natural") == "tree":
                trees.append((float(x), float(y)))
            elif "place" in tags and tags.get("name"):
                places.append((tags["name"], np.array([float(x), float(y)])))
            else:
                nodes.append((el["id"], tags, np.array([float(x), float(y)])))
        elif t == "way":
            geom = [(g["lat"], g["lon"]) for g in el.get("geometry") or []]
            if len(geom) < 2:
                continue
            pts = local(geom)
            closed = geom[0] == geom[-1] and len(geom) >= 4
            is_area = closed and any(k in tags for k in AREA_KEYS) \
                and "highway" not in tags and tags.get("natural") not in LINEAR_NATURAL \
                and "barrier" not in tags and "waterway" not in tags and "railway" not in tags
            if is_area:
                areas.append(Area(el["id"], tags, [pts[:-1]], []))
            else:
                ways.append(Way(el["id"], tags, pts))
        elif t == "relation":
            outer, inner = [], []
            for m in el.get("members", []):
                if m.get("type") != "way" or not m.get("geometry"):
                    continue
                seg = [(g["lat"], g["lon"]) for g in m["geometry"]]
                (inner if m.get("role") == "inner" else outer).append(seg)
            a = Area(el["id"], tags)
            a.outers = [local(r)[:-1] for r in _join_rings(outer)]
            a.inners = [local(r)[:-1] for r in _join_rings(inner)]
            if a.outers:
                areas.append(a)
    return OsmData(ways, areas, np.array(trees, dtype=np.float64).reshape(-1, 2), nodes, places)


def load_region(region: Region, log=print) -> OsmData:
    """All map features of the region (bbox for areas, a buffer around the route for roads)."""
    if region.route is not None:
        line = region.route[:: max(1, len(region.route) // 250)]
        if not np.array_equal(line[-1], region.route[-1]):
            line = np.vstack([line, region.route[-1]])
        lat, lon = region.frame.to_wgs84(line[:, 0], line[:, 1])
        # Buffer wide enough to cover every tile of the corridor.
        centers = np.array([((i + 0.5) * TILE, (j + 0.5) * TILE) for i, j in region.tiles])
        radius = int(polyline_distance(centers, region.route).max() + TILE)
        coords = ",".join(f"{a:.6f},{b:.6f}" for a, b in zip(lat, lon))
        f = f"(around:{radius},{coords})"
    else:
        s, w, n, e = region.wgs84_bbox(margin=40)
        f = f"({s:.6f},{w:.6f},{n:.6f},{e:.6f})"
    query = "[out:json][timeout:300];\n(" + FEATURES.replace("{f}", f) + ");\nout geom;"
    data = overpass(query, log)
    osm = parse(data, region.frame)
    if any(w.tags.get("railway") in ("rail", "light_rail", "narrow_gauge") for w in osm.ways):
        try:
            more = parse(overpass("[out:json][timeout:300];\n(" + STATION_FEATURES.replace("{f}", f) + ");\nout geom;", log),
                         region.frame)
            have = {w.id for w in osm.ways}, {a.id for a in osm.areas}
            osm.ways += [w for w in more.ways if w.id not in have[0]]
            osm.areas += [a for a in more.areas if a.id not in have[1]]
        except Exception as exc:       # (platforms are an extra: the track is built without them)
            log(f"Station platforms not loaded: {exc}")
    if any(w.tags.get("railway") == "tram" for w in osm.ways):
        try:
            more = parse(overpass("[out:json][timeout:300];\n(" + TRAM_FEATURES.replace("{f}", f) + ");\nout geom;", log),
                         region.frame)
            have = {n[0] for n in osm.nodes}
            osm.nodes += [n for n in more.nodes if n[0] not in have]
        except Exception as exc:
            log(f"Tram stops not loaded: {exc}")
    log(f"OpenStreetMap: {len(osm.ways)} lines, {len(osm.areas)} areas")
    return osm
