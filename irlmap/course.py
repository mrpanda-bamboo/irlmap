"""Start and finish of a road track, as the in-game timer and its arches use them.

At export the track gets data/irlmap_road.json: the route centreline every few metres in AC
coordinates plus the local frame (LV95 origin), so the launcher can turn points picked on the map
into AC positions later without rebuilding. data/irlmap_course.json holds the active start and
finish (AC x, y, z), the driving direction at each (unit vectors in AC x/z) and the length between.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .geo import Frame

STEP = 4.0          # m between the saved route points
MIN_LENGTH = 200.0  # m: a shorter course is refused
LEAD = 12.0         # m from the spawn to the default start line


def road_data(frame: Frame, route_xy: np.ndarray, z_of, hw_of=None) -> dict:
    """route_xy: (k, 2) local route; z_of(points) -> heights of the road under them; hw_of(points) -> half
    widths of the carriageway there (optional, sizes the start/finish arches)."""
    pts = np.asarray(route_xy, dtype=np.float64)
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] <= 0:
        return {}
    t = np.arange(0.0, s[-1], STEP)
    t = np.append(t, s[-1])
    xy = np.column_stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])])
    z = np.asarray(z_of(xy), dtype=np.float64)
    ac = np.column_stack([xy[:, 0], z, -xy[:, 1]])
    out = {"frame": [frame.e0, frame.n0], "step": STEP,
           "pts": [[round(float(a), 2) for a in p] for p in ac]}
    if hw_of is not None:
        out["hw"] = [round(float(h), 2) for h in np.asarray(hw_of(xy), dtype=np.float64)]
    return out


def _dirs(ac: np.ndarray, i: int) -> list:
    a, b = ac[max(i - 2, 0)], ac[min(i + 2, len(ac) - 1)]
    d = np.array([b[0] - a[0], b[2] - a[2]])
    n = np.hypot(*d) or 1.0
    return [round(float(d[0] / n), 4), round(float(d[1] / n), 4)]


def course_between(road: dict, i0: int, i1: int) -> dict:
    """Course from route point i0 to i1 (the run may go against the route direction)."""
    ac = np.asarray(road["pts"], dtype=np.float64)
    i0, i1 = int(np.clip(i0, 0, len(ac) - 1)), int(np.clip(i1, 0, len(ac) - 1))
    lo, hi = sorted((i0, i1))
    length = float(np.sum(np.linalg.norm(np.diff(ac[lo:hi + 1], axis=0), axis=1))) if hi > lo else 0.0
    sign = 1 if i1 >= i0 else -1
    if road.get("loop") and i1 < i0:          # round the lap: on through its first point, never against one-way streets
        length = float(np.sum(np.linalg.norm(np.diff(ac, axis=0), axis=1))) - length
        sign = 1
    d0, d1 = _dirs(ac, i0), _dirs(ac, i1)
    c = {"start": [round(float(v), 2) for v in ac[i0]], "finish": [round(float(v), 2) for v in ac[i1]],
         "start_dir": [sign * d0[0], sign * d0[1]], "finish_dir": [sign * d1[0], sign * d1[1]],
         "length": round(length, 1), "start_index": i0, "finish_index": i1}
    hw = road.get("hw")
    if hw and len(hw) == len(ac):      # half width of the road at the lines (arch size, line extent)
        c["start_hw"], c["finish_hw"] = float(hw[i0]), float(hw[i1])
    return c


def nearest_index(road: dict, lat: float, lon: float) -> tuple[int, float]:
    """Route point nearest to a WGS84 position and its distance (m)."""
    frame = Frame(*road["frame"])
    x, y = frame.to_local(lat, lon)
    ac = np.asarray(road["pts"], dtype=np.float64)
    d = np.hypot(ac[:, 0] - float(x), -ac[:, 2] - float(y))
    k = int(np.argmin(d))
    return k, float(d[k])


def to_wgs84(road: dict, p) -> list:
    lat, lon = Frame(*road["frame"]).to_wgs84(float(p[0]), -float(p[2]))
    return [round(float(lat), 6), round(float(lon), 6)]


class CourseError(ValueError):
    pass


CLOSED = 5.0         # m between end and start: a round course
HIDE = 500.0         # m below the ground: where the line of an area without start and finish lies


def close_below(line: bytes) -> bytes:
    """The game joins the end of every ideal line to its start: on a road from A to B green arrows flew from the finish
    straight through the air to the start (user feedback). The way back runs HIDE m below the ground here."""
    head = np.frombuffer(line, "<i4", 4).copy()
    n = int(head[1])
    P = np.frombuffer(line, "<f4", n * 5, 16).reshape(n, 5).copy()
    E = np.frombuffer(line, "<f4", n * 18, 16 + n * 20 + 4).reshape(n, 18).copy()
    a, b = P[-1, :3].astype(float), P[0, :3].astype(float)
    if n < 2 or np.linalg.norm(a - b) < CLOSED:
        return line
    step = float(np.clip(np.median(np.linalg.norm(np.diff(P[:, :3].astype(float), axis=0), axis=1)), 0.5, 5.0))
    low = float(P[:, 1].min()) - HIDE
    way = [a, np.array([a[0], low, a[2]]), np.array([b[0], low, b[2]]), b]
    q = []
    for u, v in zip(way[:-1], way[1:]):       # (even steps: the game looks points up by their distance)
        m = max(int(round(np.linalg.norm(v - u) / step)), 1)
        q.append(u + (v - u) * (np.arange(1, m + 1) / m)[:, None])
    q = np.concatenate(q)[:-1]
    s = P[-1, 3] + np.cumsum(np.linalg.norm(np.diff(np.vstack([a, q]), axis=0), axis=1))
    k = np.arange(n, n + len(q), dtype="<i4")
    P2 = np.column_stack([q, s, np.zeros(len(q))]).astype("<f4")
    P2[:, 4] = np.frombuffer(k.tobytes(), "<f4")
    E2 = np.repeat(E[-1:], len(q), axis=0)
    d = np.gradient(np.vstack([a, q, b]), axis=0)[1:-1]
    E2[:, 13:16] = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    E2[:, 12], E2[:, 17] = s, 0.0
    if head[2] == n:
        head[2] = n + len(q)
    head[1] = n + len(q)
    return head.tobytes() + np.vstack([P, P2]).astype("<f4").tobytes() + np.array([n + len(q)], "<i4").tobytes() \
        + np.vstack([E, E2]).astype("<f4").tobytes() + np.zeros(1, "<i4").tobytes()


def write_ideal(track_dir: Path):
    """data/ideal_line.ai, the line the game draws instead of the whole ai/fast_lane.ai: from start to finish of the
    course. An area has none until both are set (user feedback): the line then lies far below the ground."""
    d = Path(track_dir)
    out = d / "data" / "ideal_line.ai"
    try:
        b = (d / "ai" / "fast_lane.ai").read_bytes()
        c = json.loads((d / "data" / "irlmap_course.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    loop = bool(json.loads((d / "data" / "irlmap_road.json").read_text(encoding="utf-8")).get("loop")) \
        if (d / "data" / "irlmap_road.json").exists() else False
    if not c.get("custom") and not loop:
        out.write_bytes(close_below(b))       # the whole route
        return
    head = np.frombuffer(b, "<i4", 4).copy()
    n = int(head[1])
    P = np.frombuffer(b, "<f4", n * 5, 16).reshape(n, 5).copy()
    E = np.frombuffer(b, "<f4", n * 18, 16 + n * 20 + 4).reshape(n, 18).copy()
    if not c.get("custom"):
        k = np.arange(min(n, 40))
        P[:, 1] -= HIDE
        rev = False
    else:
        def at(p):
            return int(np.argmin((P[:, 0] - p[0]) ** 2 + (P[:, 2] - p[2]) ** 2 + 4 * (P[:, 1] - p[1]) ** 2))
        i0, i1 = at(c["start"]), at(c["finish"])
        rev = i1 < i0 and not loop
        k = np.arange(i0, i1 - 1, -1) if rev else np.r_[i0:n, 0:i1 + 1] if i1 < i0 else np.arange(i0, i1 + 1)
    P, E = P[k], E[k]
    step = np.r_[0.0, np.linalg.norm(np.diff(P[:, :3].astype(float), axis=0), axis=1)]
    s = np.cumsum(step)
    P[:, 3] = s
    P[:, 4] = np.frombuffer(np.arange(len(k), dtype="<i4").tobytes(), "<f4")
    if rev:                                   # driven the other way: sides, bends, direction and grade turn round
        E[:, 5:7] = E[:, [6, 5]]
        E[:, 7:9] *= -1
        E[:, 13:16] *= -1
        E[:, 17] *= -1
    E[:, 12] = np.r_[(s[:-1] + s[1:]) / 2, s[-1:]]
    if c.get("custom") and len(k) > 8:
        from .export import ailine
        E[:, 0], E[:, 1], E[:, 2] = ailine.pace(s, E[:, 4].astype(float))
    head[1] = len(k)
    if head[2] == n:
        head[2] = len(k)
    line = (head.tobytes() + P.astype("<f4").tobytes() + np.array([len(k)], "<i4").tobytes()
                    + E.astype("<f4").tobytes() + np.zeros(1, "<i4").tobytes())
    out.write_bytes(close_below(line) if c.get("custom") else line)


def area_course(track_dir: Path, start, finish, max_off=60.0, via=()) -> tuple[dict, bytes] | None:
    """Course and ideal line between two WGS84 points anywhere on the streets of an area, by way of the points in
    via, None if the track has
    no street network (road tracks, tracks built before)."""
    from . import network
    net = network.load(track_dir)
    if net is None:
        return None
    road = json.loads((Path(track_dir) / "data" / "irlmap_road.json").read_text(encoding="utf-8"))
    frame = Frame(*road["frame"])
    ends = []
    for ll in (start, *via, finish):
        x, y = frame.to_local(*ll)
        k, d = net.nearest(float(x), float(y))
        if d > max_off:
            raise CourseError("Start and finish must be on a street of the track.")
        ends.append(k)
    path = net.route_via(ends)
    if not path:
        raise CourseError("There is no way by car between these places.")
    Q, hw = net.line(path)
    length = float(np.hypot(*np.diff(Q[:, :2], axis=0).T).sum())
    if length < MIN_LENGTH:
        raise CourseError(f"Start and finish are too close together (at least {MIN_LENGTH:.0f} m).")
    ac = np.column_stack([Q[:, 0], Q[:, 2], -Q[:, 1]])

    def dirs(i, j):
        d = ac[j, [0, 2]] - ac[i, [0, 2]]
        return [round(float(v), 4) for v in d / max(float(np.hypot(*d)), 1e-9)]
    c = {"start": [round(float(v), 2) for v in ac[0]], "finish": [round(float(v), 2) for v in ac[-1]],
         "start_dir": dirs(0, min(4, len(ac) - 1)), "finish_dir": dirs(max(len(ac) - 5, 0), len(ac) - 1),
         "length": round(length, 1), "start_hw": float(hw[0]), "finish_hw": float(hw[-1]), "custom": True, "area": True,
         "via_ll": [[round(float(a), 6), round(float(b), 6)] for a, b in via],
         "way": [[round(float(v), 1) for v in p] for p in ac[::4]] + [[round(float(v), 1) for v in ac[-1]]]}
    return c, network.ideal(Q, hw)


def set_course(track_dir: Path, start, finish, max_off=60.0, save=True, via=()) -> dict:
    """Snap two WGS84 points to the route and write data/irlmap_course.json (save=False: only look at it)."""
    data = Path(track_dir) / "data"
    found = area_course(track_dir, start, finish, max_off, via)
    if found is not None:
        c, line = found
        if save:
            (data / "irlmap_course.json").write_text(json.dumps(c), encoding="utf-8")
            (data / "ideal_line.ai").write_bytes(close_below(line))
        return c
    try:
        road = json.loads((data / "irlmap_road.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise CourseError("This track was built with an older version. Rebuild it to set start and finish.")
    i0, d0 = nearest_index(road, *start)
    i1, d1 = nearest_index(road, *finish)
    if max(d0, d1) > max_off:
        raise CourseError("Start and finish must be on the road of the track.")
    c = course_between(road, i0, i1)
    if c["length"] < MIN_LENGTH:
        raise CourseError(f"Start and finish are too close together (at least {MIN_LENGTH:.0f} m).")
    c["custom"] = True
    if save:
        (data / "irlmap_course.json").write_text(json.dumps(c), encoding="utf-8")
        write_ideal(track_dir)
    return c


def lap_course(road: dict) -> dict:
    """City lap (closed road line): start and finish are the same line, LEAD m after the spawn."""
    ac = np.asarray(road["pts"], dtype=np.float64)
    i0 = min(int(round(LEAD / road.get("step", STEP))), len(ac) - 1)
    c = course_between(road, i0, i0)
    c["length"] = round(float(np.sum(np.linalg.norm(np.diff(ac, axis=0), axis=1))), 1)
    c["loop"] = True
    return c


def default_course(road: dict) -> dict:
    """The whole route, the start line LEAD m after the spawn (the car drives through the arch)."""
    if road.get("loop"):
        return lap_course(road)
    last = len(road["pts"]) - 1
    i0 = min(int(round(LEAD / road.get("step", STEP))), max(last - 1, 0))
    return course_between(road, i0, last)


def carry_custom(old_dir: Path, new_dir: Path, max_off=60.0) -> dict | None:
    """After a rebuild: the user's own start/finish of the old track snapped onto the new road (WGS84, so a
    moved frame does not matter). None when there was none or it no longer lies on the road."""
    try:
        old_c = json.loads((Path(old_dir) / "data" / "irlmap_course.json").read_text(encoding="utf-8"))
        old_r = json.loads((Path(old_dir) / "data" / "irlmap_road.json").read_text(encoding="utf-8"))
        new_r = json.loads((Path(new_dir) / "data" / "irlmap_road.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not old_c.get("custom"):
        return None
    if old_c.get("area"):
        try:
            return set_course(new_dir, to_wgs84(old_r, old_c["start"]), to_wgs84(old_r, old_c["finish"]), max_off,
                              via=old_c.get("via_ll") or ())
        except CourseError:
            return None
    i0, d0 = nearest_index(new_r, *to_wgs84(old_r, old_c["start"]))
    i1, d1 = nearest_index(new_r, *to_wgs84(old_r, old_c["finish"]))
    if max(d0, d1) > max_off:
        return None
    c = course_between(new_r, i0, i1)
    if c["length"] < MIN_LENGTH:
        return None
    c["custom"] = True
    (Path(new_dir) / "data" / "irlmap_course.json").write_text(json.dumps(c), encoding="utf-8")
    write_ideal(new_dir)
    return c


def reset_course(track_dir: Path) -> dict:
    """Back to the whole route (first to last point)."""
    data = Path(track_dir) / "data"
    road = json.loads((data / "irlmap_road.json").read_text(encoding="utf-8"))
    c = default_course(road)
    (data / "irlmap_course.json").write_text(json.dumps(c), encoding="utf-8")
    write_ideal(track_dir)
    return c


def read_course(track_dir: Path, c: dict | None = None) -> dict | None:
    """The course (or c) with start/finish also as WGS84 (for the map), or None. Areas: free = start and finish may
    be any place on a street; without them (no course set) the flags wait on the city lap."""
    data = Path(track_dir) / "data"
    try:
        c = dict(c) if c is not None else json.loads((data / "irlmap_course.json").read_text(encoding="utf-8"))
        road = json.loads((data / "irlmap_road.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    c["free"] = (data / "irlmap_net.json").exists()
    if c["free"]:
        way = c.pop("way", None)
        c["set"] = bool(c.get("custom"))
        a, b = (c["start"], c["finish"]) if c["set"] else (road["pts"][0], road["pts"][len(road["pts"]) // 3])
        c["start_ll"], c["finish_ll"] = to_wgs84(road, a), to_wgs84(road, b)
        c["route_ll"] = [to_wgs84(road, p) for p in (way or [])[::2] + (way or [])[-1:]]
        return c
    c["start_ll"], c["finish_ll"] = to_wgs84(road, c["start"]), to_wgs84(road, c["finish"])
    c["route_ll"] = [to_wgs84(road, p) for p in road["pts"][::5]]
    return c
