"""What is built over and beside a place, on the real triangles: may a pole, lamp or mast stand here, how high
does the wire under this deck run, where does the drivable surface of a bridge end. The road index the signs used
knows ground roads only, so lamps and masts of the street below went through the bridge over it (Hardbrücke)."""

from __future__ import annotations

import math

import numpy as np

from .. import native

RAIL_FREE = 1.75        # m from a rail head on the same level that no pole stands in
PARAPET_ROOM = 1.0      # m a deck reaches beyond its carriageway (skirt, parapet, railing)


class Space:
    def __init__(self, drive, solid=(), rails=()):
        """drive, solid: lists of triangle arrays (n, 3, 3): drivable surfaces; decks, viaducts, slabs.
        rails: vertices (n, 3) of the rail heads."""
        sets = [(np.asarray(t, float).reshape(-1, 3, 3), f) for f, group in ((1, drive), (2, solid)) for t in group if len(t)]
        self.ok = native.lib is not None and bool(sets)
        self.rails = {}
        for p in np.asarray(rails, float).reshape(-1, 3):
            self.rails.setdefault((math.floor(p[0] / 2), math.floor(p[1] / 2)), []).append(p)
        if not self.ok:
            return
        T = np.concatenate([t for t, _ in sets])
        self.o = np.r_[T.reshape(-1, 3)[:, :2].mean(axis=0), 0.0]
        self.bvh = native.Bvh(T - self.o, np.concatenate([np.full(len(t), f, np.uint8) for t, f in sets]))

    def _hit(self, P, z0, z1, want):
        if z1 <= z0:
            return np.zeros(len(P), bool)
        O = np.column_stack([P, np.full(len(P), z1)]) - self.o
        return self.bvh.cast(O, (0, 0, -1), z1 - z0, want, True)[1] >= 0

    def free(self, p, z0, z1, margin=0.3) -> bool:
        """No carriageway at the foot within margin, nothing built between z0 and z1, no track beside it."""
        if not self.ok:
            return True
        p = np.asarray(p, float)[:2]
        a = np.arange(8) * np.pi / 4
        ring = np.column_stack([np.cos(a), np.sin(a)])
        P = np.vstack([p, p + ring * margin])
        if self._hit(P, z0 - 0.6, z0 + 1.2, 1).any():
            return False
        P = np.vstack([p, p + ring * 0.5, p + ring * (margin + PARAPET_ROOM)])
        if self._hit(P, z0 + 1.2, z1 + 0.3, 3).any():
            return False
        return not self.on_track(p, z0)

    def on_track(self, p, z, room=RAIL_FREE) -> bool:
        i, j = math.floor(p[0] / 2), math.floor(p[1] / 2)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                for q in self.rails.get((i + di, j + dj), ()):
                    if abs(q[2] - z) < 1.5 and math.hypot(q[0] - p[0], q[1] - p[1]) < room:
                        return True
        return False

    def ceiling(self, P, z, side=1.6, above=2.5):
        """Height of the lowest thing over points P (n, 2) at rail height z (n,), also `side` m beside them (inf: open)."""
        P, z = np.asarray(P, float).reshape(-1, 2), np.asarray(z, float).reshape(-1)
        out = np.full(len(P), np.inf)
        if not self.ok:
            return out
        for dx, dy in ((0, 0), (side, 0), (-side, 0), (0, side), (0, -side)):
            O = np.column_stack([P + (dx, dy), z + above]) - self.o
            t, i, _ = self.bvh.cast(O, (0, 0, 1), 40.0, 3)
            out = np.where(i >= 0, np.minimum(out, z + above + t), out)
        return out

    def floor(self, P, z, up=0.6, down=1.2):
        """Height of what is built underfoot at P (n, 2) near height z (n,) (nan: nothing), and whether it is a carriageway."""
        P, z = np.asarray(P, float).reshape(-1, 2), np.asarray(z, float).reshape(-1)
        out, road = np.full(len(P), np.nan), np.zeros(len(P), bool)
        if not self.ok:
            return out, road
        O = np.column_stack([P, z + up]) - self.o
        for want in (2, 1):
            t, i, _ = self.bvh.cast(O, (0, 0, -1), up + down, want)
            h = np.where(i >= 0, z + up - t, np.nan)
            if want == 1:
                road = np.isfinite(h) & ~(out > h + 0.06)       # (a footway laid over the edge of a road is no road)
            out = np.fmax(out, h)
        return out, road

    def edge(self, p, n, z, reach=16.0, step=0.25, tol=0.9):
        """From p at height z sideways along n: how far the drivable surface carries on at this level (gaps up to
        1 m do not end it) and its height there; None if there is none."""
        if not self.ok:
            return None
        t = np.arange(0.0, reach, step)
        O = np.column_stack([np.asarray(p, float)[:2] + np.asarray(n, float)[:2] * t[:, None], np.full(len(t), z + tol)]) - self.o
        d, i, _ = self.bvh.cast(O, (0, 0, -1), 2 * tol, 1)
        on = np.flatnonzero(i >= 0)
        if not len(on) or t[on[0]] > 2.5:
            return None
        last = on[0]
        for k in on[1:]:
            if t[k] - t[last] > 1.0:
                break
            last = k
        return float(t[last]), float(z + tol - d[last])
