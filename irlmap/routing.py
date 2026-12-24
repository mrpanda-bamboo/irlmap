"""Own road routing on the OpenStreetMap graph (A* by travel time)."""

from __future__ import annotations

import heapq
import math
import re

import numpy as np

from .geo import wgs84_to_lv95
from .sources.osm import overpass

SPEED = {  # km/h when no maxspeed is tagged
    "motorway": 120, "trunk": 100, "primary": 80, "secondary": 70, "tertiary": 60,
    "motorway_link": 60, "trunk_link": 60, "primary_link": 50, "secondary_link": 50, "tertiary_link": 40,
    "unclassified": 50, "residential": 30, "living_street": 15, "road": 40, "service": 20, "track": 15,
}
SNAP_M = 1500  # waypoints from search (village or municipality centres) may lie off the road
ROUTABLE = "|".join(k for k in SPEED if k not in ("service", "track"))
# Swiss "Fahrverbot" signs are mapped on several keys; agricultural/forestry = "ausgenommen land- und
# forstwirtschaftlicher Verkehr" (closed to us). destination ("Zubringerdienst gestattet") stays routable but
# costs more, so a route only uses it when there is no other way.
CLOSED = "no|private|agricultural|forestry|delivery|permit|military|emergency"
DESTINATION_COST = 5.0
# A start or finish point clicked on a side street next to the main road makes the run begin with a
# turn out of that street: such a short lead-in onto a bigger road is cut off (also at the end).
LEAD_MAX = 250.0          # m
RANK = {"motorway": 9, "trunk": 8, "primary": 7, "secondary": 6, "tertiary": 5, "unclassified": 3,
        "residential": 2, "living_street": 1, "road": 2}


class RouteError(RuntimeError):
    pass


def _speed(tags):
    m = re.match(r"\s*(\d+)", tags.get("maxspeed", ""))
    v = float(m.group(1)) if m else SPEED.get(tags["highway"], 30)
    return max(10.0, min(v, 130.0))


def _graph(bbox, log):
    s, w, n, e = bbox
    q = (f'[out:json][timeout:180];way["highway"~"^({ROUTABLE})$"]["access"!~"^({CLOSED})$"]'
         f'["motor_vehicle"!~"^({CLOSED})$"]["vehicle"!~"^({CLOSED})$"]["motorcar"!~"^({CLOSED})$"]'
         f'["area"!="yes"]({s:.5f},{w:.5f},{n:.5f},{e:.5f})->.r;'
         f'.r out body qt;.r >;out skel qt;rel(bw.r)["type"="restriction"];out body qt;')
    data = overpass(q, log)
    coords, ways, rels = {}, [], []
    for el in data["elements"]:
        if el["type"] == "node":
            coords[el["id"]] = (el["lat"], el["lon"])
        elif el["type"] == "way":
            ways.append(el)
        elif el["type"] == "relation":
            rels.append(el)
    ids = list(coords)
    lat = np.array([coords[i][0] for i in ids])
    lon = np.array([coords[i][1] for i in ids])
    e_, n_ = wgs84_to_lv95(lat, lon)
    xy = {i: (float(a), float(b)) for i, a, b in zip(ids, e_, n_)}
    adj: dict[int, list] = {}
    info = {}
    for wy in ways:
        t = wy.get("tags", {})
        info[wy["id"]] = (RANK.get(t.get("highway", "").replace("_link", ""), 2), t.get("ref") or t.get("name") or wy["id"])
        nodes = [nd for nd in wy["nodes"] if nd in xy]
        ow = t.get("oneway")
        fwd = True
        back = not (ow in ("yes", "1", "true") or t.get("highway") in ("motorway", "motorway_link")
                    or t.get("junction") in ("roundabout", "circular"))
        if ow == "-1":
            fwd, back = False, True
        v = _speed(t) / 3.6
        if "destination" in (t.get("access"), t.get("motor_vehicle"), t.get("vehicle"), t.get("motorcar")):
            v /= DESTINATION_COST
        for a, b in zip(nodes, nodes[1:]):
            d = math.dist(xy[a], xy[b])
            if fwd:
                adj.setdefault(a, []).append((b, d / v, wy["id"]))
            if back:
                adj.setdefault(b, []).append((a, d / v, wy["id"]))
    return xy, coords, adj, restrictions(rels), info


def _edge_way(adj, a, b):
    best = min((w for w in adj.get(a, ()) if w[0] == b), key=lambda w: w[1], default=None)
    return best[2] if best else None


def _lead(p, adj, xy, info):
    """Index where a short first street of path p meets a more important road, or 0."""
    street = lambda w: info.get(w, (2, w))   # noqa: E731
    first = street(_edge_way(adj, p[0], p[1]))
    total = sum(math.dist(xy[a], xy[b]) for a, b in zip(p, p[1:]))
    run = 0.0
    for k in range(1, len(p)):
        w = street(_edge_way(adj, p[k - 1], p[k]))
        if w[1] != first[1]:
            return k - 1 if w[0] > first[0] and total - run > 3 * LEAD_MAX else 0
        run += math.dist(xy[p[k - 1]], xy[p[k]])
        if run > LEAD_MAX:
            return 0
    return 0


def trim_leads(path, xy, adj, info):
    """Cut a short first (and last) street off the route when it only leads onto a more important road:
    the run then starts (ends) on that road. At most LEAD_MAX metres each, and only on long routes."""
    if len(path) < 3 or not info:
        return path
    path = path[_lead(path, adj, xy, info):]
    radj = {}   # the end: the same test on the reversed path, edges looked up in the travel direction
    for a, lst in adj.items():
        for b, c, w in lst:
            radj.setdefault(b, []).append((a, c, w))
    rev = path[::-1]
    return rev[_lead(rev, radj, xy, info):][::-1]


def restrictions(rels):
    """Turn restrictions {(from way, via node): ("no", {to ways}) | ("only", {to ways})}. Only the common
    form with a via node is used (via ways are rare in Switzerland). Restrictions for other vehicles
    (restriction:hgv etc.) and those with exceptions for cars are ignored."""
    out = {}
    for rel in rels:
        t = rel.get("tags", {})
        kind = t.get("restriction") or t.get("restriction:motorcar") or ""
        if not kind.startswith(("no_", "only_")) or "motorcar" in t.get("except", ""):
            continue
        frm = [m["ref"] for m in rel.get("members", []) if m.get("role") == "from" and m.get("type") == "way"]
        to = [m["ref"] for m in rel.get("members", []) if m.get("role") == "to" and m.get("type") == "way"]
        via = [m["ref"] for m in rel.get("members", []) if m.get("role") == "via" and m.get("type") == "node"]
        if len(frm) != 1 or len(via) != 1 or not to:
            continue
        mode = "no" if kind.startswith("no_") else "only"
        key = (frm[0], via[0])
        if key in out and out[key][0] == mode:
            out[key][1].update(to)
        else:
            out[key] = (mode, set(to))
    return out


def _allowed(restr, came_way, node, to_way):
    r = restr.get((came_way, node)) if came_way is not None else None
    if r is None:
        return True
    mode, ways = r
    return (to_way not in ways) if mode == "no" else (to_way in ways)


def _nearest(xy, adj, e, n, label):
    best, bd = None, float("inf")
    for nid in adj:
        p = xy[nid]
        d = (p[0] - e) ** 2 + (p[1] - n) ** 2
        if d < bd:
            best, bd = nid, d
    if best is None or bd > SNAP_M ** 2:
        far = f"{math.sqrt(bd):.0f} m" if best is not None else "far"
        raise RouteError(f"Point {label} is {far} away from the nearest drivable road (max. {SNAP_M} m).")
    return best


def _astar(xy, adj, src, dst, vmax=130 / 3.6, restr=None):
    """A* by travel time. With turn restrictions the search state is (node, way we came on), so a
    forbidden turn at a junction is never taken."""
    restr = restr or {}
    goal = xy[dst]
    h = lambda nid: math.dist(xy[nid], goal) / vmax
    start = (src, None)
    open_ = [(h(src), 0.0, start)]
    came = {start: None}
    cost = {start: 0.0}
    end = None
    while open_:
        _, g, st = heapq.heappop(open_)
        u, uw = st
        if u == dst:
            end = st
            break
        if g > cost.get(st, float("inf")):
            continue
        for v, w, way in adj.get(u, ()):
            if not _allowed(restr, uw, u, way):
                continue
            ns = (v, way)
            ng = g + w
            if ng < cost.get(ns, float("inf")):
                cost[ns] = ng
                came[ns] = st
                heapq.heappush(open_, (ng + h(v), ng, ns))
    if end is None:
        raise RouteError("No route found (one-way streets, driving bans or disconnected road networks).")
    path, ways, st = [], set(), end
    while st is not None:
        path.append(st[0])
        if st[1] is not None:
            ways.add(st[1])
        st = came[st]
    return path[::-1], ways, cost[end]


def route(waypoints: list[tuple[float, float]], log=print) -> dict:
    """waypoints: [(lat, lon), ...] -> {coords: [[lat, lon]...], length_m, duration_s, way_ids}."""
    if len(waypoints) < 2:
        raise RouteError("Set at least a start and a destination.")
    lat = np.array([p[0] for p in waypoints])
    lon = np.array([p[1] for p in waypoints])
    span = max(lat.max() - lat.min(), (lon.max() - lon.min()) * 0.68)
    m = max(0.01, span * 0.25)
    # Snap outward to a 0.02° grid so nearby waypoints reuse the cached road graph.
    g = 0.02
    bbox = (math.floor((lat.min() - m) / g) * g, math.floor((lon.min() - m / 0.68) / g) * g,
            math.ceil((lat.max() + m) / g) * g, math.ceil((lon.max() + m / 0.68) / g) * g)
    xy, coords, adj, restr, info = _graph(bbox, log)
    es, ns = wgs84_to_lv95(lat, lon)
    labels = ["A"] + [str(i) for i in range(1, len(waypoints) - 1)] + ["B"]
    nodes = [_nearest(xy, adj, float(a), float(b), lb) for a, b, lb in zip(es, ns, labels)]
    full, way_ids, total = [nodes[0]], set(), 0.0
    for a, b in zip(nodes, nodes[1:]):
        if a == b:
            continue
        path, ways, t = _astar(xy, adj, a, b, restr=restr)
        full += path[1:]
        way_ids |= ways
        total += t
    full = trim_leads(full, xy, adj, info)
    pts = [coords[n] for n in full]
    length = sum(math.dist(xy[a], xy[b]) for a, b in zip(full, full[1:]))
    return {"coords": [[float(a), float(b)] for a, b in pts], "length_m": length,
            "duration_s": total, "way_ids": sorted(way_ids)}
