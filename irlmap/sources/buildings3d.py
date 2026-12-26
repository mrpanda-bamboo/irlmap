"""swissBUILDINGS3D 3.0 (swisstopo): every Swiss building as a 3D model with its real roof shape (LOD2).

Delivered per map sheet (about 4.4 x 3 km) as zipped CityGML 2.0 through the STAC API of
data.geo.admin.ch, yearly releases; the newest release of each sheet is used. A building is a set of
planar polygons: RoofSurface, WallSurface, GroundSurface, in LV95 with heights above sea level (LN02, the
same as swissALTI3D). Attributes used: OBJEKTART (Gebaeude Einzelhaus, Hochhaus, Sakrales Gebaeude,
Industrie..., Treibhaus, Offenes Gebaeude, Flugdach, ...), EGID (federal building id).

Downloads are cached like every other source; the parsed sheet is cached as a pickle next to it."""

from __future__ import annotations

import io
import pickle
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field

import numpy as np

from .. import net
from ..geo import Region

STAC = "https://data.geo.admin.ch/api/stac/v0.9/collections/ch.swisstopo.swissbuildings3d_3_0/items"
PARSE_VERSION = 1
_GML = "{http://www.opengis.net/gml}"
_BLDG = "{http://www.opengis.net/citygml/building/2.0}"
_GEN = "{http://www.opengis.net/citygml/generics/2.0}"
_KINDS = {"RoofSurface": "roof", "WallSurface": "wall", "GroundSurface": "ground"}


@dataclass
class Building3D:
    """One building (or building part) in the local frame (x east, y north, z up, metres)."""
    kind: str                                   # OBJEKTART
    egid: str
    roofs: list = field(default_factory=list)   # (n, 3) arrays, planar polygons
    walls: list = field(default_factory=list)
    grounds: list = field(default_factory=list)

    def footprint(self) -> np.ndarray | None:
        """Largest ground polygon (x, y), or None."""
        if not self.grounds:
            return None
        ring = _outline(self.grounds)
        g = max(self.grounds, key=lambda p: abs(_area(p[:, :2])))[:, :2]
        return ring if ring is not None and abs(_area(ring)) >= abs(_area(g)) else g

    @property
    def top(self) -> float:
        return max(float(p[:, 2].max()) for p in self.roofs + self.walls) if (self.roofs or self.walls) else 0.0

    @property
    def base(self) -> float:
        polys = self.grounds or self.walls
        return min(float(p[:, 2].min()) for p in polys) if polys else 0.0


def _outline(polys):
    """Outer ring of a surface cut into triangles: the edges only one of them has, joined end to end (the
    model's ground comes as triangles; the largest one alone was 29 % of the house). None if it does not close."""
    count, xy = {}, {}
    for p in polys:
        k = [(int(round(x * 50)), int(round(y * 50))) for x, y in p[:, :2]]
        for a, b, q in zip(k, k[1:] + k[:1], p[:, :2]):
            xy.setdefault(a, q)
            if a != b:
                e = (a, b) if a < b else (b, a)
                count[e] = count.get(e, 0) + 1
    nb = {}
    for (a, b), n in count.items():
        if n % 2:
            nb.setdefault(a, []).append(b)
            nb.setdefault(b, []).append(a)
    best, size, done = None, 0.0, set()
    for start in nb:
        if start in done:
            continue
        ring, prev, at = [start], None, start
        while len(ring) <= len(nb) + 1:
            done.add(at)
            step = [c for c in nb[at] if c != prev and (c not in done or c == start and len(ring) > 2)]
            if not step:
                ring = []
                break
            prev, at = at, step[0]
            if at == start:
                break
            ring.append(at)
        if len(ring) >= 3:
            r = np.array([xy[k] for k in ring], float)
            if abs(_area(r)) > size:
                best, size = r, abs(_area(r))
    return best


def _area(xy):
    x, y = xy[:, 0], xy[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _sheets(region: Region) -> dict:
    """{sheet: citygml url} of the newest release for every sheet touching the region."""
    lat0, lon0, lat1, lon1 = region.wgs84_bbox(margin=50.0)
    bbox = f"{lon0:.6f},{lat0:.6f},{lon1:.6f},{lat1:.6f}"      # (STAC: lon, lat)
    out, years = {}, {}
    url = f"{STAC}?bbox={bbox}&limit=100"
    import json
    while url:
        doc = json.loads(net.fetch(url, suffix=".json"))
        for f in doc.get("features", []):
            parts = f["id"].split("_")             # swissbuildings3d_3_0_<year>[_<sheet>]
            if len(parts) < 5:
                continue                           # (whole-country GDB releases)
            year, sheet = int(parts[3]), parts[4]
            gml = [a["href"] for a in f["assets"].values() if "citygml" in a["href"]]
            if gml and year > years.get(sheet, 0):
                years[sheet], out[sheet] = year, gml[0]
        nxt = [l["href"] for l in doc.get("links", []) if l.get("rel") == "next"]
        url = nxt[0] if nxt else None
    return out


def _parse(blob: bytes) -> list:
    """All buildings of one zipped CityGML sheet, in LV95: [(kind, egid, {roof/wall/ground: [arrays]})]."""
    z = zipfile.ZipFile(io.BytesIO(blob))
    name = next(n for n in z.namelist() if n.lower().endswith(".gml"))
    out = []
    with z.open(name) as fh:
        stack = []                                 # open Building / BuildingPart elements
        for ev, el in ET.iterparse(fh, events=("start", "end")):
            tag = el.tag
            if ev == "start":
                if tag in (_BLDG + "Building", _BLDG + "BuildingPart"):
                    stack.append({"kind": "", "egid": "", "roof": [], "wall": [], "ground": []})
                continue
            if not stack:
                el.clear()
                continue
            cur = stack[-1]
            if tag == _GEN + "stringAttribute":
                key = el.get("name")
                val = el.findtext(_GEN + "value") or ""
                if key == "OBJEKTART" and not cur["kind"]:
                    cur["kind"] = val
                elif key == "EGID" and not cur["egid"]:
                    cur["egid"] = val
            elif tag.startswith(_BLDG) and tag[len(_BLDG):] in _KINDS:
                kind = _KINDS[tag[len(_BLDG):]]
                for pl in el.iter(_GML + "posList"):
                    v = np.array(pl.text.split(), float).reshape(-1, 3)
                    if len(v) >= 4:
                        cur[kind].append(v[:-1])  # (closed ring: last = first)
                el.clear()
            elif tag in (_BLDG + "Building", _BLDG + "BuildingPart"):
                b = stack.pop()
                if b["roof"] or b["wall"]:
                    out.append((b["kind"], b["egid"], {k: b[k] for k in ("roof", "wall", "ground")}))
                el.clear()
    return out


def _sheet(url: str) -> list:
    path = net.cache_path(url + f"|parsed{PARSE_VERSION}", ".pkl")
    if path.exists():
        return pickle.loads(path.read_bytes())
    data = _parse(net.fetch(url, suffix=".zip", timeout=600))
    tmp = path.with_suffix(".part")
    tmp.write_bytes(pickle.dumps(data, protocol=pickle.HIGHEST_PROTOCOL))
    tmp.replace(path)
    return data


def load(region: Region, log=print) -> list[Building3D] | None:
    """Buildings inside the region (local frame), None if the service is not reachable."""
    try:
        sheets = _sheets(region)
    except (RuntimeError, ValueError, KeyError) as e:
        log(f"swissBUILDINGS3D not available ({e}); buildings from OSM footprints")
        return None
    fr = region.frame
    x0, y0, x1, y1 = region.bounds
    out, seen = [], set()
    for sheet, url in sorted(sheets.items()):
        try:
            items = _sheet(url)
        except (RuntimeError, ValueError, zipfile.BadZipFile, ET.ParseError) as e:
            log(f"swissBUILDINGS3D sheet {sheet} failed ({e})")
            continue
        for kind, egid, surf in items:
            polys = surf["roof"] + surf["wall"]
            c = polys[0][0]
            x, y = c[0] - fr.e0, c[1] - fr.n0
            if not (x0 - 20 <= x <= x1 + 20 and y0 - 20 <= y <= y1 + 20):
                continue
            key = (round(float(c[0]), 2), round(float(c[1]), 2), round(float(c[2]), 2))
            if key in seen:                      # (sheets overlap at their edges)
                continue
            seen.add(key)
            off = np.array([fr.e0, fr.n0, 0.0])
            out.append(Building3D(kind, egid, [p - off for p in surf["roof"]], [p - off for p in surf["wall"]],
                                  [p - off for p in surf["ground"]]))
    log(f"swissBUILDINGS3D: {len(out)} buildings with real roof shapes from {len(sheets)} map sheets")
    return out


# -- merging with the OSM footprints -------------------------------------------------------------
SKIP_KINDS = {"Unterirdisches Gebaeude", "Gebaeude unsichtbar"}
_OSM_KIND = {"Sakrales Gebaeude": "church", "Kapelle": "chapel", "Hochhaus": "apartments",
             "Treibhaus": "greenhouse", "Offenes Gebaeude": "roof", "Flugdach": "roof",
             "Lagertank": "storage_tank", "Turm": "tower", "Hochkamin": "chimney"}


def _hull(xy):
    """Convex hull (counter-clockwise) of points (n, 2)."""
    p = sorted(set(map(tuple, np.round(xy, 3))))
    if len(p) < 3:
        return None

    def half(pts):
        out = []
        for q in pts:
            while len(out) >= 2 and ((out[-1][0] - out[-2][0]) * (q[1] - out[-2][1])
                                     - (out[-1][1] - out[-2][1]) * (q[0] - out[-2][0])) <= 0:
                out.pop()
            out.append(q)
        return out
    lo, hi = half(p), half(p[::-1])
    return np.array(lo[:-1] + hi[:-1], float)


PILLAR_AREA, PILLAR_SLIM = 14.0, 2.5


def is_pillar(b) -> bool:
    """A thin tower modelled as an ordinary house without a building number (masts, shafts, bridge stairs:
    14 of them, 7 m2 and 15 m high, along the Hardbruecke). As a house it gets a facade and stands there as a
    meaningless pillar. Real towers and chimneys have their own kind and stay."""
    if b.kind != "Gebaeude Einzelhaus" or b.egid or not b.roofs:
        return False
    P = np.concatenate(b.walls + b.roofs)
    size = P.max(axis=0) - P.min(axis=0)
    return (sum(abs(_area(p[:, :2])) for p in b.roofs) < PILLAR_AREA
            and size[2] > PILLAR_SLIM * max(float(size[:2].max()), 2.0))


DECK_ROOM = 1.5     # m from a bridge's surface down to the roof of a house under it


def _under_deck(ring, decks, dem):
    """Height that a house standing under a bridge may have (None: it stands under none). The surface model shows the
    bridge there: its flat roof was built at the height of the carriageway and came out of the asphalt."""
    from ..scene.roads import _project_many
    from ..scene.trees import points_in_polygon
    lo, hi = ring.min(axis=0), ring.max(axis=0)
    near = [r for r in decks if (r.pts.min(axis=0) - r.hw < hi).all() and (r.pts.max(axis=0) + r.hw > lo).all()]
    if not near:
        return None
    step = max(1.0, float(np.sqrt((hi - lo).prod() / 400)))
    gx, gy = np.meshgrid(np.arange(lo[0] + step / 2, hi[0], step), np.arange(lo[1] + step / 2, hi[1], step))
    p = np.column_stack([gx.ravel(), gy.ravel()])
    p = p[points_in_polygon(p, ring)]
    if not len(p):
        return None
    g = np.asarray(dem.sample(p[:, 0], p[:, 1]), float)
    room = np.full(len(p), np.inf)
    for r in near:
        t, d, _ = _project_many(p, r.pts[:-1], r.pts[1:])
        k = d.argmin(axis=1)
        i = np.arange(len(p))
        z = r.z[k] + np.clip(t[i, k], 0, 1) * (r.z[k + 1] - r.z[k])
        on = (d[i, k] < r.hw + 0.5) & (z - g > 2.5)
        room[on] = np.minimum(room[on], (z - g)[on])
    under = np.isfinite(room)
    if under.mean() < 0.3:
        return None
    return float(room[under].min()) - DECK_ROOM


def bridge_piers(areas, roads, dem=None) -> int:
    """Piers of big bridges are in the building model as houses (Bern, Kornhausbruecke: 8 x 8 m and 38 m
    high, windows all the way up). A slender one under or right beside a deck that ends at about the
    deck's height becomes a plain concrete wall body. One that only OSM knows is dropped: its height
    would be read off the deck above it, and the deck has piers of its own. Returns how many."""
    decks = [r for r in roads if r.bridge and not r.tunnel and r.z is not None and len(r.pts) > 1]
    if not decks:
        return 0
    n = 0
    for a in list(areas):
        b = getattr(a, "b3d", None)
        if b is None and "building" in a.tags and a.outers and dem is not None:
            o = np.asarray(a.outers[0], float)
            size, c = np.ptp(o, axis=0).max(), (o.min(axis=0) + o.max(axis=0)) / 2
            for r in decks if size < 18.0 else ():
                d = np.hypot(*(r.pts - c).T)
                i = int(np.argmin(d))
                if d[i] < r.hw + 4.0 + size / 2 and r.z[i] - float(dem.sample(c[:1], c[1:])[0]) > 8.0:
                    areas.remove(a)
                    n += 1
                    break
            else:
                room = _under_deck(o, decks, dem)
                if room is not None and room < 2.2:
                    areas.remove(a)
                elif room is not None:
                    a.tags["irl:max_height"] = f"{room:.2f}"
            continue
        if b is None or not (b.walls or b.roofs) or b.kind.startswith("Mauer"):
            continue
        P = np.concatenate(b.walls + b.roofs)
        lo, hi = P.min(axis=0), P.max(axis=0)
        size = hi - lo
        if size[2] < 10.0 or size[2] < 1.6 * max(size[0], size[1]) or max(size[0], size[1]) > 16.0:
            continue
        c = (lo[:2] + hi[:2]) / 2
        for r in decks:
            d = np.hypot(*(r.pts - c).T)
            i = int(np.argmin(d))
            if d[i] < r.hw + 3.0 + size[:2].max() / 2 and abs(hi[2] - r.z[i]) < 5.0:
                a.tags["b3d:kind"] = "Mauer gross"
                n += 1
                break
    return n


def merge(areas, b3d, log=print):
    """Replace the OSM building footprints by the swissBUILDINGS3D buildings (in place).

    Each 3D building becomes a building area whose outline is its real ground polygon, with the tags
    of the OSM building it stands in (building type, levels, name ...), and the 3D model attached
    as `area.b3d` (`area.orig`: the outline before roads.push_buildings may move it). OSM buildings
    that no 3D building covers stay as they are (new buildings, not in the model yet)."""
    from ..scene.trees import points_in_polygon
    osm = [a for a in areas if "building" in a.tags and a.outers]
    if not b3d or not osm:
        return 0
    grid = {}
    for k, a in enumerate(osm):
        lo, hi = a.outers[0].min(axis=0), a.outers[0].max(axis=0)
        for cx in range(int(lo[0] // 32), int(hi[0] // 32) + 1):
            for cy in range(int(lo[1] // 32), int(hi[1] // 32) + 1):
                grid.setdefault((cx, cy), []).append(k)

    def containing(p):
        for k in grid.get((int(p[0] // 32), int(p[1] // 32)), ()):
            if points_in_polygon(p[None], osm[k].outers[0])[0]:
                return k
        return None
    used, new, rings3d = set(), [], []
    nid, pillars = -1, 0
    for b in b3d:
        if b.kind in SKIP_KINDS:
            continue
        if is_pillar(b):
            pillars += 1
            continue
        fp = b.footprint()
        if fp is None or abs(_area(fp)) < 4.0:
            pts = np.concatenate([w[:, :2] for w in b.walls + b.roofs]) if (b.walls or b.roofs) else None
            fp = _hull(pts) if pts is not None else None
        if fp is None or len(fp) < 3:
            continue
        if _area(fp) < 0:
            fp = fp[::-1]
        # (a point that is inside for sure: the mean of an L-shaped outline can lie in its yard)
        c = max(b.grounds, key=lambda p: abs(_area(p[:, :2])))[:, :2].mean(axis=0) if b.grounds else fp.mean(axis=0)
        k = containing(c)
        if k is not None:
            used.add(k)
            tags = dict(osm[k].tags)
        else:
            tags = {"building": _OSM_KIND.get(b.kind, "yes")}
        tags["b3d:kind"] = b.kind
        from ..sources.osm import Area
        a = Area(nid, tags, [fp.copy()], [])
        nid -= 1
        a.b3d, a.orig = b, fp.copy()
        new.append(a)
        rings3d.append(fp)
    # OSM buildings without a 3D building inside them: keep unless a 3D outline covers their centre
    # (an OSM polygon a little off the real house would be a second, overlapping house).
    kept = 0
    drop = set(used)
    for k, a in enumerate(osm):
        if k in drop:
            continue
        c = a.outers[0].mean(axis=0)
        if any(points_in_polygon(c[None], r)[0] for r in rings3d
               if (r.min(axis=0) <= c).all() and (r.max(axis=0) >= c).all()):
            drop.add(k)
        else:
            kept += 1
    gone = {id(osm[k]) for k in drop}
    areas[:] = [a for a in areas if id(a) not in gone] + new
    log(f"Buildings: {len(new)} real 3D buildings (swissBUILDINGS3D), {kept} OSM-only footprints kept"
        + (f", {pillars} thin towers without a building number left out" if pillars else ""))
    return len(new)
