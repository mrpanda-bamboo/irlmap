"""Road suggestions near a point: twisty, hilly, drivable stretches worth turning into a track.

Candidates are chains of OSM roads (secondary to unclassified) joined by shared name or route
number. They are scored by curvature (degrees of turning per km), climb from swisstopo's height
profile service and length, then lightly penalised by distance from the user.

Only roads that are fun to DRIVE: paved, open to cars, through roads (no dead end), not mostly in
town (50 km/h, lots of side streets) and with few junctions per km.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

from . import net
from .geo import Frame
from .sources import osm

CLASSES = ("primary", "secondary", "tertiary", "unclassified")
PROFILE_URL = "https://api3.geo.admin.ch/rest/services/profile.json"


UNPAVED = {"unpaved", "gravel", "fine_gravel", "compacted", "dirt", "earth", "ground", "grass", "mud", "sand",
           "pebblestone", "wood", "grass_paver"}
JOIN_GRID = 0.5          # m: way nodes closer than this are one node
# narrow farm lanes (unclassified) are often twisty but no fun with two cars: main roads first
CLASS_WEIGHT = {"primary": 0.9, "secondary": 1.0, "tertiary": 0.9, "unclassified": 0.5}


def _query(lat, lon, radius_m):
    return (f'[out:json][timeout:120];way["highway"~"^({"|".join(CLASSES)}|residential|living_street)$"]'
            f'["access"!~"no|private"]["tunnel"!~"yes"](around:{radius_m},{lat:.4f},{lon:.4f});out tags geom;')


def _drivable(t):
    """A candidate piece: main class, paved, open to cars."""
    return (t.get("highway") in CLASSES and t.get("surface", "asphalt") not in UNPAVED
            and t.get("tracktype", "grade1") == "grade1" and t.get("motor_vehicle", "yes") not in ("no", "private")
            and t.get("motorcar", "yes") not in ("no", "private"))


def _urban(t):
    sp = str(t.get("maxspeed", ""))
    return sp in ("CH:urban", "30", "20", "40", "50") or t.get("highway") in ("residential", "living_street")


def _node_keys(pts):
    return {(int(round(x / JOIN_GRID)), int(round(y / JOIN_GRID))) for x, y in pts}


def _network(ways, frame):
    """Every way's nodes on a 0.5 m grid -> how many different streets use each node."""
    users = defaultdict(set)
    for w in ways:
        g = w.get("geometry", [])
        if len(g) < 2:
            continue
        t = w.get("tags", {})
        key = t.get("ref") or t.get("name") or f"#{w.get('id')}"
        ll = np.array([(p["lat"], p["lon"]) for p in g])
        x, y = frame.to_local(ll[:, 0], ll[:, 1])
        for k in _node_keys(np.column_stack([x, y])):
            users[k].add(key)
    return users


def _quality(key, pts, users):
    """(junctions per km, dead ends 0..2) of one chain against the whole road network."""
    keys = [(int(round(x / JOIN_GRID)), int(round(y / JOIN_GRID))) for x, y in pts]
    junctions = sum(1 for k in set(keys[1:-1]) if len(users.get(k, ())) > 1 and users[k] - {key})
    length = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
    dead = sum(1 for k in (keys[0], keys[-1]) if not (users.get(k, set()) - {key}))
    return junctions / max(length / 1000, 0.5), dead


def _chains(ways, frame):
    """Join ways sharing a name/ref end to end into longer stretches (local xy, metres)."""
    groups = defaultdict(list)
    names = defaultdict(lambda: defaultdict(float))   # key -> street name -> mapped length
    urban = defaultdict(float)                        # key -> length in town
    weight = defaultdict(float)                       # key -> class weight x length
    for w in ways:
        t = w.get("tags", {})
        key = t.get("ref") or t.get("name")
        if not key or len(w.get("geometry", [])) < 2 or not _drivable(t):
            continue
        ll = np.array([(g["lat"], g["lon"]) for g in w["geometry"]])
        x, y = frame.to_local(ll[:, 0], ll[:, 1])
        groups[key].append(np.column_stack([x, y]))
        piece = float(np.linalg.norm(np.diff(groups[key][-1], axis=0), axis=1).sum())
        if _urban(t):
            urban[key] += piece
        w = CLASS_WEIGHT.get(t.get("highway"), 0.5)
        try:   # a mapped width under 4.5 m is a single-lane road
            if float(str(t.get("width", "9")).split()[0]) < 4.5:
                w *= 0.7
        except ValueError:
            pass
        weight[key] += w * piece
        if t.get("name"):
            names[key][t["name"]] += float(np.linalg.norm(np.diff(groups[key][-1], axis=0), axis=1).sum())
    out = []
    for key, parts in groups.items():
        parts = [p for p in parts if len(p) >= 2]
        while parts:
            chain = parts.pop(0)
            grown = True
            while grown:   # attach any part that touches either end, flipping it if needed
                grown = False
                for k, p in enumerate(parts):
                    if np.hypot(*(chain[-1] - p[0])) < 3:
                        chain = np.vstack([chain, p[1:]])
                    elif np.hypot(*(chain[-1] - p[-1])) < 3:
                        chain = np.vstack([chain, p[::-1][1:]])
                    elif np.hypot(*(chain[0] - p[-1])) < 3:
                        chain = np.vstack([p[:-1], chain])
                    elif np.hypot(*(chain[0] - p[0])) < 3:
                        chain = np.vstack([p[::-1][:-1], chain])
                    else:
                        continue
                    parts.pop(k)
                    grown = True
                    break
            named = names.get(key)
            label = max(named, key=named.get) if named else (f"Road {key}" if key[:1].isdigit() else key)
            total = sum(float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) for p in groups[key])
            out.append((label, chain, key, urban[key] / max(total, 1.0), weight[key] / max(total, 1.0)))
    return out


def _curvature(pts):
    """Turning in degrees per km, measured on a 20 m resampled line (ignores tiny OSM jitter)."""
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    if seg[-1] < 200:
        return 0.0, seg[-1]
    s = np.arange(0, seg[-1], 20.0)
    p = np.column_stack([np.interp(s, seg, pts[:, 0]), np.interp(s, seg, pts[:, 1])])
    h = np.unwrap(np.arctan2(np.diff(p[:, 1]), np.diff(p[:, 0])))
    turn = np.degrees(np.abs(np.diff(h)))
    turn = turn[turn < 150]   # reversals are joins between parallel pieces, not corners
    return float(turn.sum() / (seg[-1] / 1000)), float(seg[-1])


def _climb(frame, pts):
    """Total ascent and descent along the line from the swisstopo profile service (metres)."""
    lv = np.column_stack([pts[:, 0] + frame.e0, pts[:, 1] + frame.n0])
    step = max(1, len(lv) // 150)
    geom = {"type": "LineString", "coordinates": lv[::step].round(1).tolist()}
    try:   # POST: a long line does not fit into a GET URL
        r = requests.post(PROFILE_URL, params={"sr": 2056, "nb_points": 300}, data=json.dumps(geom), timeout=30,
                          headers={"User-Agent": net.USER_AGENT, "Content-Type": "application/json"})
        r.raise_for_status()
        z = np.array([d["alts"]["DTM2"] for d in r.json()])
        dz = np.diff(z)
        return float(dz[dz > 0].sum()), float(-dz[dz < 0].sum()), float(z.min()), float(z.max())
    except Exception:
        return 0.0, 0.0, 0.0, 0.0


def near(lat: float, lon: float, radius_m: int = 15000, count: int = 6, log=print) -> list[dict]:
    frame = Frame.around(lat, lon)
    data = osm.overpass(_query(lat, lon, radius_m), log=log)
    ways = data.get("elements", [])
    chains = _chains(ways, frame)
    users = _network(ways, frame)
    cands = []
    for key, pts, osm_key, town, cls in chains:
        twist, length = _curvature(pts)
        if not 2500 <= length <= 40000:
            if length > 40000:   # very long roads: keep the twistiest 15 km window
                pts = _best_window(pts, 15000)
                twist, length = _curvature(pts)
            else:
                continue
        if twist < 120 or town > 0.6:      # straight, or a town street: not worth a track
            continue
        jpk, dead = _quality(osm_key, pts, users)
        mid = pts[len(pts) // 2]
        dist = float(np.hypot(*mid))
        # a good drive: corners, few side roads, leads somewhere, out of town
        drive = (math.exp(-max(0.0, jpk - 1.5) / 2.5) * (1 - 0.7 * town) * cls
                 * (0.55 if dead == 2 else 0.8 if dead else 1.0) * min(1.0, length / 6000) ** 0.5)
        cands.append({"key": key, "pts": pts, "twist": twist, "length": length, "dist": dist,
                      "jpk": jpk, "dead": dead, "town": town, "drive": drive})
    cands.sort(key=lambda c: -c["twist"] * min(c["length"], 12000) ** 0.5 * c["drive"])
    out = []
    top = cands[: count * 3]
    with ThreadPoolExecutor(6) as pool:
        climbs = list(pool.map(lambda c: _climb(frame, c["pts"]), top))
    for c, (up, down, zmin, zmax) in zip(top, climbs):
        c.update(up=up, down=down, zmin=zmin, zmax=zmax)
        c["fun"] = (min(c["twist"], 900) / 900 * 55 + min(up + down, 1500) / 1500 * 30
                    + min(c["length"], 12000) / 12000 * 15)          # the road itself, wherever it is
        c["score"] = c["fun"] * math.exp(-c["dist"] / (2.5 * radius_m)) * c["drive"]
    seen = set()
    ranked = []
    for c in sorted(top, key=lambda c: -c["score"]):
        if c["key"] not in seen:   # one entry per road
            seen.add(c["key"])
            ranked.append(c)
    # user feedback: "only one in five was a good road" -> plain roads (few corners, little climb) go when there are
    # at least three better ones
    good = [c for c in ranked if c["fun"] >= FUN_MIN]
    if len(good) >= 3:
        ranked = good
    for c in ranked[:count]:
        p = c["pts"]
        idx = np.linspace(0, len(p) - 1, 5).round().astype(int)
        la, lo = frame.to_wgs84(p[idx, 0], p[idx, 1])
        line_la, line_lo = frame.to_wgs84(p[::max(1, len(p) // 120), 0], p[::max(1, len(p) // 120), 1])
        out.append({"name": c["key"], "km": round(c["length"] / 1000, 1), "twist": round(c["twist"]),
                    "climb": round(c["up"]), "descent": round(c["down"]), "top": round(c["zmax"]),
                    "away_km": round(c["dist"] / 1000, 1), "score": round(c["score"], 1),
                    "waypoints": [[float(a), float(b)] for a, b in zip(la, lo)],
                    "line": [[float(a), float(b)] for a, b in zip(line_la, line_lo)],
                    "why": _why(c)})
    return out


FUN_MIN = 24.0    # corners + climb + length score (0-100) a suggested road needs (see suggest())


def _best_window(pts, span):
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    best, best_s = -1.0, 0.0
    for s in np.arange(0, max(1.0, seg[-1] - span), 1000.0):
        a, b = np.searchsorted(seg, s), np.searchsorted(seg, s + span)
        t, _ = _curvature(pts[a:b + 1])
        if t > best:
            best, best_s = t, s
    a, b = np.searchsorted(seg, best_s), np.searchsorted(seg, best_s + span)
    return pts[a:b + 1]


def _why(c):
    bits = []
    if c["twist"] > 600:
        bits.append("very twisty")
    elif c["twist"] > 350:
        bits.append("lots of corners")
    elif c["twist"] > 180:
        bits.append("flowing")
    if c["up"] + c["down"] > 700:
        bits.append(f"{c['zmax'] - c['zmin']:.0f} m height difference")
    elif c["up"] + c["down"] > 250:
        bits.append("hilly")
    if c["length"] > 9000:
        bits.append("long")
    if c.get("jpk", 9) < 1.0 and c.get("town", 1) < 0.15:
        bits.append("few junctions")
    return ", ".join(bits) or "quiet road"
