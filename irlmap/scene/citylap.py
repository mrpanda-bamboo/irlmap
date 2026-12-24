"""City lap: closed loops over the main streets of an area track.

An area has no route, so it had no timing, no AI line and no traffic. find() looks for closed loops on the
OSM road graph (one-way streets, driving bans and turn restrictions respected, no U-turns, never crossing
themselves, so a loop never runs over and under the same bridge). The first loop is the lap that is timed;
all of them are lanes for the traffic cars.
"""

from __future__ import annotations

import heapq
import math
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from .. import routing

INSET = 70.0            # m a loop stays away from the edge of the map
LENGTH = (1500.0, 9000.0)
TARGET = 5000.0         # m: the lap length that scores best (a 2 km square gives 3-6 km)
STEP = 1.5              # m between the points of a finished loop
SMOOTH = 4.0            # m: sigma of the smoothing along the loop (street corners become curves)
COST = {9: 1.0, 8: 1.0, 7: 1.0, 6: 1.0, 5: 1.1, 3: 1.8, 2: 3.0, 1: 8.0}      # by routing.RANK
MAX_DUP = 0.12          # share of a loop that may be driven twice (both directions of one street)
REUSE = 5.0             # cost factor of a street the loop already uses
STRAIGHT = 60.0         # m around the start line that should be straight


@dataclass
class Loop:
    xy: np.ndarray      # (n, 2) local metres, closed: the last point repeats the first
    roads: list         # the Road pieces it runs on
    length: float
    score: float


def _crosses(P):
    """Does the closed polyline cross itself away from its shared nodes?"""
    A, B = P, np.roll(P, -1, axis=0)
    n = len(P)
    d = B - A

    def side(o, v, q):
        return v[:, None, 0] * (q[None, :, 1] - o[:, None, 1]) - v[:, None, 1] * (q[None, :, 0] - o[:, None, 0])
    s1, s2 = side(A, d, A), side(A, d, B)
    hit = (s1 * s2 < -1e-6) & ((s1 * s2).T < -1e-6)
    i, j = np.nonzero(hit)
    return bool(((np.abs(i - j) > 1) & (np.abs(i - j) < n - 1)).any())


def _closed_smooth(P, sigma_m, step):
    n = len(P)
    f = np.fft.rfftfreq(n, d=step)
    g = np.exp(-2 * (np.pi * f * sigma_m) ** 2)
    return np.column_stack([np.fft.irfft(np.fft.rfft(P[:, k]) * g, n) for k in (0, 1)])


def _closed_resample(P, step):
    Q = np.vstack([P, P[:1]])
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(Q, axis=0).T))]
    n = max(8, int(round(s[-1] / step)))
    t = np.arange(n) * s[-1] / n
    return np.column_stack([np.interp(t, s, Q[:, 0]), np.interp(t, s, Q[:, 1])]), float(s[-1])


def _onto(P, lines):
    """Points moved onto the nearest built centreline (at most 4 m)."""
    from . import roads as R
    a = np.concatenate([q[:-1] for q in lines])
    b = np.concatenate([q[1:] for q in lines])
    out = P.copy()
    for c0 in range(0, len(P), 256):
        p = P[c0:c0 + 256]
        t, dist, _ = R._project_many(p, a, b)
        k = dist.argmin(axis=1)
        rr = np.arange(len(p))
        q = a[k] + (b[k] - a[k]) * np.clip(t[rr, k], 0, 1)[:, None]
        ok = dist[rr, k] < 4.0
        out[c0:c0 + 256][ok] = q[ok]
    return out


def _start(P, step, roads):
    """Index of the best start line: a straight stretch of a wide two-way main road on the ground."""
    n = len(P)
    m = int(STRAIGHT / step)
    d = np.roll(P, -1, axis=0) - P
    h = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    h3 = np.concatenate([h, h, h])
    bend = np.array([np.ptp(h3[n + i - m // 2:n + i + m]) for i in range(n)])
    bend = np.abs(bend)
    cost = np.minimum(bend, 3.0) * 10
    pts = [(r, r.pts) for r in roads]
    allp = np.concatenate([p for _, p in pts])
    own = np.concatenate([np.full(len(p), k) for k, (_, p) in enumerate(pts)])
    for i in range(0, n, 4):
        r = pts[own[int(np.hypot(*(allp - P[i]).T).argmin())]][0]
        cost[i:i + 4] += (30 if r.bridge or r.tunnel else 0) + (8 if r.ring else 0) + (3 if r.oneway else 0) - r.priority
    return int(cost.argmin())


def _leg(xy, adj, restr, state, goals, used, taken, back=None):
    """Cheapest way on from `state` (from node, node, way) to one of the `goals` nodes, or exactly onto the
    edge `back`. The search runs on edges: no U-turn, no forbidden turn. Returns the list of states after
    the first, or None."""
    G = np.array([xy[g] for g in goals])
    c = G.mean(axis=0)
    spread = float(np.hypot(*(G - c).T).max())

    def h(n):
        return max(0.0, math.dist(xy[n], c) - spread)
    q, k = [(h(state[1]), 0, 0.0, state)], 0
    cost, came = {state: 0.0}, {state: None}
    while q:
        _, _, g, st = heapq.heappop(q)
        if g > cost[st]:
            continue
        done = st == back if back is not None else st[1] in goals
        if done and st != state:
            out = []
            while came[st] is not None:
                out.append(st)
                st = came[st]
            return out[::-1]
        u, v, w = st
        for x, c_, w2 in adj.get(v, ()):
            if x == u or not routing._allowed(restr, w, v, w2):
                continue
            e = frozenset((v, x))
            ng = g + c_ * (REUSE if e in used else 1.0) * (2.0 if e in taken else 1.0)
            ns = (v, x, w2)
            if ng < cost.get(ns, math.inf):
                cost[ns], came[ns] = ng, st
                k += 1
                heapq.heappush(q, (ng + h(x), k, ng, ns))
    return None


def _core(adj):
    """Nodes of the largest part of the graph in which every node can be reached from every other."""
    radj = {}
    for a, lst in adj.items():
        for b, _, _ in lst:
            radj.setdefault(b, []).append(a)

    def reach(start, nxt):
        seen, todo = {start}, [start]
        while todo:
            for b in nxt(todo.pop()):
                if b not in seen:
                    seen.add(b)
                    todo.append(b)
        return seen
    left, best = {a for a, lst in adj.items() if lst}, set()
    while len(left) > len(best):
        n = next(iter(left))
        part = reach(n, lambda x: [b for b, _, _ in adj.get(x, ())]) & reach(n, lambda x: radj.get(x, []))
        best = max(best, part, key=len)
        left -= part | {n}
    return best


def _search(xy, adj, info, restr, center, size, sense, taken, why):
    """Candidate loops through rings of waypoints around the centre, as lists of states (from, to, way)."""
    main = [n for n, lst in adj.items() if any(info[w][0] >= 5 for _, _, w in lst)]
    if len(main) < 8:
        main = [n for n, lst in adj.items() if any(info[w][0] >= 3 for _, _, w in lst)]
    if len(main) < 8:
        return
    M = np.array([xy[n] for n in main])
    seen = set()
    for shift in ((0.0, 0.0), (0.12, 0.0), (-0.12, 0.0), (0.0, 0.12), (0.0, -0.12)):
        for frac in (0.40, 0.30, 0.20):
            for k in (3, 4, 5):
                for rot in range(2):
                    ang = sense * 2 * np.pi * (np.arange(k) / k + rot / (2 * k))
                    want = center + size * (np.array(shift) + frac * np.column_stack([np.cos(ang), np.sin(ang)]))
                    wp = [int(np.hypot(*(M - w).T).argmin()) for w in want]
                    wp = [w for i, w in enumerate(wp) if w != wp[i - 1]]
                    if len(wp) < 3 or tuple(wp) in seen:
                        continue
                    seen.add(tuple(wp))
                    why["tried"] += 1
                    goals = [{main[i] for i in np.flatnonzero(np.hypot(*(M - M[w]).T) < 60.0)} for w in wp]
                    a = main[wp[0]]
                    b, _, w = max(adj[a], key=lambda x: info[x[2]][0])
                    first = (a, b, w)
                    path, used, st = [first], {frozenset((a, b))}, first
                    for i in range(1, len(wp) + 1):
                        last = i == len(wp)
                        leg = _leg(xy, adj, restr, st, {b} if last else goals[i], used, taken, first if last else None)
                        if leg is None:
                            path = None
                            break
                        path += leg
                        used |= {frozenset(x[:2]) for x in leg}
                        st = path[-1]
                    if path is None:
                        why["no way"] += 1
                        continue
                    yield path[:-1]            # (the last state is the first again)


def find(region, roads, log=print, count=3) -> list[Loop]:
    """Up to `count` loops: the lap, one the other way round, one over other streets. [] if the area has none."""
    s, w, n, e = region.wgs84_bbox(margin=0)
    g = 0.02
    bbox = (math.floor(s / g) * g, math.floor(w / g) * g, math.ceil(n / g) * g, math.ceil(e / g) * g)
    _, coords, adj, restr, info = routing._graph(bbox, log)
    xy = {}
    ids = list({*adj, *(b for lst in adj.values() for b, _, _ in lst)})
    lx, ly = region.frame.to_local(np.array([coords[i][0] for i in ids]), np.array([coords[i][1] for i in ids]))
    for i, a, b in zip(ids, np.asarray(lx), np.asarray(ly)):
        xy[i] = (float(a), float(b))
    x0, y0, x1, y1 = region.bounds
    inside = {i: x0 + INSET < p[0] < x1 - INSET and y0 + INSET < p[1] < y1 - INSET for i, p in xy.items()}
    # only streets that are built: judged by place, not by way id (roundabout pieces are joined into one way)
    edges = [(a, b, w) for a, lst in adj.items() if inside[a] for b, _, w in lst if inside[b]]
    if not edges:
        return []
    lines = [r for r in roads if r.z is not None and len(r.pts) > 1]
    allp = np.concatenate([r.pts for r in lines])
    own = np.concatenate([np.full(len(r.pts), k) for k, r in enumerate(lines)])
    mid = np.array([[(xy[a][0] + xy[b][0]) / 2, (xy[a][1] + xy[b][1]) / 2] for a, b, _ in edges])
    near, dist = np.empty(len(mid), int), np.empty(len(mid))
    for c0 in range(0, len(mid), 256):
        d = np.hypot(allp[None, :, 0] - mid[c0:c0 + 256, None, 0], allp[None, :, 1] - mid[c0:c0 + 256, None, 1])
        near[c0:c0 + 256], dist[c0:c0 + 256] = d.argmin(axis=1), d.min(axis=1)
    by_id = defaultdict(set)
    for k, r in enumerate(lines):
        by_id[r.id].add(k)
    graph, road_of = {}, {}
    for (a, b, w), k, d in zip(edges, near, dist):
        if w not in by_id and d > 4.0:
            continue
        graph.setdefault(a, []).append((b, math.dist(xy[a], xy[b]) * COST.get(info[w][0], 3.0), w))
        road_of[w] = road_of.get(w, set()) | by_id.get(w, {int(own[k])})
    core = _core(graph)
    graph = {a: [e for e in lst if e[0] in core] for a, lst in graph.items() if a in core}
    center, size = np.array([(x0 + x1) / 2, (y0 + y1) / 2]), min(x1 - x0, y1 - y0)
    why = Counter()

    def best(sense, taken):
        top = None
        for path in _search(xy, graph, info, restr, center, size, sense, taken, why):
            P = np.array([xy[a] for a, _, _ in path])
            seg = np.hypot(*(np.roll(P, -1, axis=0) - P).T)
            total = float(seg.sum())
            if not LENGTH[0] <= total <= LENGTH[1]:
                why["length"] += 1
                continue
            if _crosses(P):
                why["crosses itself"] += 1
                continue
            es = [frozenset(x[:2]) for x in path]
            n_ = Counter(es)
            dup = float(sum(q for e_, q in zip(es, seg) if n_[e_] > 1)) / total
            if dup > MAX_DUP:
                why["back and forth"] += 1
                continue
            again = float(sum(q for e_, q in zip(es, seg) if e_ in taken)) / total
            small = float(sum(q for x, q in zip(path, seg) if info[x[2]][0] < 5)) / total
            # how round it is (1 = circle): out along one side of a dual carriageway and back the other is no lap
            q = np.roll(P, -1, axis=0)
            area = abs(float((P[:, 0] * q[:, 1] - q[:, 0] * P[:, 1]).sum())) / 2
            compact = 4 * np.pi * area / total ** 2
            score = 1.5 * compact - abs(total - TARGET) / TARGET - 3.0 * dup - 1.0 * small - 0.8 * again
            if top is None or score > top[0]:
                top = (score, es, {k for x in path for k in road_of[x[2]]}, P, again)
        return top

    loops, taken = [], set()
    for sense in (-1, 1, -1)[:count]:          # (clockwise first: right turns)
        t = best(sense, taken)
        if t is None:
            continue
        score, es, rs, P, again = t
        if len(loops) >= 2 and again > 0.7:    # a third one only if it brings new streets
            continue
        taken |= set(es)
        mine = [lines[k] for k in sorted(rs)]
        Q, _ = _closed_resample(P, STEP)
        Q, _ = _closed_resample(_onto(Q, [r.pts for r in mine]), STEP)
        Q, length = _closed_resample(_closed_smooth(Q, SMOOTH, STEP), STEP)
        Q = np.roll(Q, -_start(Q, STEP, mine), axis=0)
        loops.append(Loop(np.vstack([Q, Q[:1]]), mine, length, score))
    if loops:
        log("City lap: " + ", ".join(f"{q.length / 1000:.1f} km" for q in loops) + " (lap, more loops for traffic)")
    else:
        log("City lap: no closed loop over main streets found " + str(dict(why)))
    return loops
