"""The streets of an area as a small graph (data/irlmap_net.json), so start and finish can be set anywhere in it later:
the launcher finds the way between them, writes the ideal line for exactly that way and the course for the timer.

Without start and finish an area has no ideal line: it is a town with many streets, not a course."""

from __future__ import annotations

import heapq
import json
import math

import numpy as np

EVERY = 6.0          # m between the saved points of a street
JOIN = 9.0           # m: how far the end of a street may be from the line of the one it joins
LEVEL = 1.6          # m: more height between them is a bridge over it
UTURN = 80.0         # m: what a turn of more than 150 degrees costs
SMOOTH = 3.0         # m: sigma of the line's smoothing (street corners become curves)


def build(roads, height=None) -> dict:
    """roads: finished scene roads; height(xy, near) -> the surface as drawn. Local x east, y north, z up."""
    from .scene import roads as R
    out, idx, by_node = [], [], {}
    for ri, r in enumerate(roads):
        if r.z is None or len(r.pts) < 2 or r.priority < 2 or r.surface == "gravel":
            continue
        on = R.driven(r)
        if not on.any():
            continue
        s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(r.pts, axis=0).T))]
        take = set(np.searchsorted(s, np.arange(0.0, s[-1], EVERY)).tolist()) | {len(s) - 1}
        for q in (r.nodes if r.nodes is not None else ()):       # junctions are points of their own
            d = np.hypot(*(r.pts - q).T)
            k = int(d.argmin())
            if d[k] < JOIN:
                take.add(k)
                by_node.setdefault((round(float(q[0]), 1), round(float(q[1]), 1)), []).append((len(out), k))
        k = np.array(sorted(take))
        z = np.asarray(r.z, float)[k]
        if height is not None:
            zd = np.asarray(height(r.pts[k], z), float)
            z = np.where(np.isfinite(zd) & (np.abs(zd - z) < LEVEL), zd, z)
        out.append({"p": [[round(float(a), 2), round(float(b), 2), round(float(c), 2)] for (a, b), c in zip(r.pts[k], z)],
                    "hw": round(float(r.hw), 2), "one": int(bool(r.oneway)), "pr": int(r.priority)})
        idx.append({int(v): i for i, v in enumerate(k)})
    links = []
    for ends in by_node.values():
        for a in range(len(ends)):
            for b in range(a):
                (ra, ka), (rb, kb) = ends[a], ends[b]
                if ra == rb:
                    continue
                pa, pb = out[ra]["p"][idx[ra][ka]], out[rb]["p"][idx[rb][kb]]
                if abs(pa[2] - pb[2]) < LEVEL:
                    links.append([ra, idx[ra][ka], rb, idx[rb][kb]])
    return {"version": 1, "roads": out, "links": links}


class Net:
    def __init__(self, data: dict):
        self.roads = data["roads"]
        self.first, n = [], 0
        for r in self.roads:
            self.first.append(n)
            n += len(r["p"])
        self.P = np.array([p for r in self.roads for p in r["p"]], float).reshape(-1, 3)
        self.of = np.repeat(np.arange(len(self.roads)), [len(r["p"]) for r in self.roads])
        self.adj = [[] for _ in range(n)]
        for r, f in zip(self.roads, self.first):
            cost = 1.0 if r["pr"] >= 5 else 1.25 if r["pr"] >= 3 else 1.8
            for k in range(len(r["p"]) - 1):
                a, b = f + k, f + k + 1
                d = float(np.linalg.norm(self.P[a] - self.P[b]))
                self.adj[a].append((b, d * cost))
                if not r["one"]:
                    self.adj[b].append((a, d * cost))
        for ra, ka, rb, kb in data["links"]:
            a, b = self.first[ra] + ka, self.first[rb] + kb
            d = float(np.linalg.norm(self.P[a] - self.P[b])) + 0.01
            self.adj[a].append((b, d))
            self.adj[b].append((a, d))

    def nearest(self, x, y):
        d = np.hypot(self.P[:, 0] - x, self.P[:, 1] - y)
        k = int(d.argmin())
        return k, float(d[k])

    def route(self, a: int, b: int, frm: int = -1):
        """Point indices of the best way from a to b, None if there is none. Turning on the spot costs UTURN."""
        P, goal = self.P, self.P[b]

        def h(k):
            return math.dist(P[k], goal)
        best, came = {(a, frm): 0.0}, {(a, frm): None}
        heap = [(h(a), 0.0, a, frm)]
        while heap:
            _, g, k, frm = heapq.heappop(heap)
            if g > best.get((k, frm), math.inf):
                continue
            if k == b:
                path, st = [], (k, frm)
                while st is not None:
                    path.append(st[0])
                    st = came[st]
                return path[::-1]
            for m, c in self.adj[k]:
                back = frm if frm >= 0 else None
                if m == frm:
                    c += UTURN
                elif back is not None:
                    u, v = P[k, :2] - P[back, :2], P[m, :2] - P[k, :2]
                    lu, lv = math.hypot(*u), math.hypot(*v)
                    if lu > 0.5 and lv > 0.5 and (u @ v) / (lu * lv) < -0.85:
                        c += UTURN
                # (a joint of a few centimetres has no direction: the point before it goes on counting)
                prev = frm if math.dist(P[k, :2], P[m, :2]) < 0.5 and frm >= 0 else k
                st = (m, prev)
                if g + c < best.get(st, math.inf):
                    best[st] = g + c
                    came[st] = (k, frm)
                    heapq.heappush(heap, (g + c + h(m), g + c, m, prev))
        return None

    def route_via(self, ends):
        """The way through all points of ends in their order (a point is passed in the direction the way comes, so
        there is no turning at it unless nothing else is possible)."""
        path = []
        for a, b in zip(ends, ends[1:]):
            if a == b:
                continue
            leg = self.route(a, b, path[-2] if len(path) > 1 else -1)
            if not leg:
                return None
            path += leg[1:] if path else leg
        return path or None

    def line(self, path):
        """(xyz every ailine.STEP m, half widths) along a way: rounded at the corners, straight between."""
        from .export import ailine
        P = self.P[path]
        hw = np.array([self.roads[self.of[k]]["hw"] for k in path])
        keep = np.r_[True, np.hypot(*np.diff(P[:, :2], axis=0).T) > 0.3]
        P, hw = P[keep], hw[keep]
        s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(P[:, :2], axis=0).T))]
        t = np.linspace(0, s[-1], max(4, int(s[-1] / ailine.STEP) + 1))
        Q = np.column_stack([np.interp(t, s, P[:, k]) for k in range(3)])
        w = np.interp(t, s, hw)
        rad = int(3 * SMOOTH / ailine.STEP)
        g = np.exp(-0.5 * (np.arange(-rad, rad + 1) * ailine.STEP / SMOOTH) ** 2)
        g /= g.sum()

        def soft(v):          # (mirrored through the ends: they stay where they are)
            v = np.r_[2 * v[0] - v[rad:0:-1], v, 2 * v[-1] - v[-2:-rad - 2:-1]] if len(v) > rad + 1 else np.pad(v, rad, mode="edge")
            return np.convolve(v, g, mode="valid")
        Q[:, 0], Q[:, 1] = soft(Q[:, 0]), soft(Q[:, 1])
        return Q, w


def load(track_dir):
    from pathlib import Path
    try:
        return Net(json.loads((Path(track_dir) / "data" / "irlmap_net.json").read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError):
        return None


def ideal(Q, hw) -> bytes:
    """The ideal line (ai file) along a way of the net."""
    from .export import ailine
    off = ailine.racing_offset(Q[:, :2], hw.copy(), hw.copy())
    d = np.gradient(Q[:, :2], axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    xy = Q[:, :2] + np.column_stack([d[:, 1], -d[:, 0]]) * off[:, None]
    return ailine.along(np.column_stack([xy, Q[:, 2] - 0.02 * np.abs(off) + ailine.LIFT]), hw + off, hw - off)
