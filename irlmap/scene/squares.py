"""Town squares as they are built: one even asphalt surface with a round gravel area in the middle.

The survey draws such a square as paving with garden patches cut out of it (a square in a test town: an oval of
1100 m2 with trees and sixteen small patches round it). Left as they were, the patches showed the photo and the noise
of the terrain model gave the place steps of two metres (user feedback). find() recognises them, Levelled puts the
ground of the whole place on one plane, paved.build paves the small patches, paint() makes the middle gravel."""

from __future__ import annotations

import numpy as np

from ..sources.buildings3d import _hull
from .trees import points_in_polygon

PATCH = (15.0, 320.0)       # m2 of one small patch
MIDDLE = (400.0, 4000.0)    # m2 of the middle
REACH = 26.0                # m between the centres of neighbouring patches
LEAST = 6                   # small patches around the middle
SPREAD = 60.0               # m from the middle's centre to the furthest patch
HOUSES = 0.05               # share of the place houses may cover
SLOPE = 0.045               # a steeper place is a garden on a hill
BLEND = 7.0                 # m over which the plane runs out into the ground outside


def _area(p):
    return 0.5 * abs(float(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1))))


class Square:
    def __init__(self, hull, middle, patches):
        self.hull, self.middle, self.patches = hull, middle, patches
        self.plane = None


def find(av, houses=()) -> list[Square]:
    if av is None:
        return []
    G = [np.asarray(o, float)[:, :2] for o, h in av.polys.get("Gartenanlage", []) if len(o) >= 4]
    if not G:
        return []
    A, C = np.array([_area(g) for g in G]), np.array([g.mean(axis=0) for g in G])
    hc = np.array([np.asarray(h, float).mean(axis=0) for h in houses]).reshape(-1, 2)
    ha = np.array([_area(np.asarray(h, float)) for h in houses])
    around = [(np.asarray(o, float)[:, :2], h) for o, h in av.polys.get("uebrige_befestigte", []) + av.polys.get("Strasse_Weg", [])]
    out = []
    for m in np.flatnonzero((A >= MIDDLE[0]) & (A <= MIDDLE[1])):
        hull = _hull(G[m])
        size = np.ptp(G[m], axis=0)
        if hull is None or A[m] < 0.88 * _area(hull) or size.max() > 1.8 * size.min():
            continue                        # (not round)
        near = np.flatnonzero((A >= PATCH[0]) & (A <= PATCH[1]) & (np.hypot(*(C - C[m]).T) < SPREAD))
        # linked to one another round the middle
        group, todo = set(), [k for k in near if np.hypot(*(G[m] - C[k]).T).min() < REACH]
        while todo:
            k = todo.pop()
            if k in group:
                continue
            group.add(k)
            todo += [q for q in near if q not in group and np.hypot(*(C[q] - C[k])) < REACH]
        if len(group) < LEAST:
            continue
        ang = np.sort(np.arctan2(*(C[sorted(group)] - C[m]).T[::-1]))
        if np.diff(np.r_[ang, ang[0] + 2 * np.pi]).max() > np.pi * 0.75:
            continue                        # (only on one side of it)
        ring = _hull(np.concatenate([G[k] for k in group] + [G[m]]))
        if len(hc) and ha[points_in_polygon(hc, ring)].sum() > HOUSES * _area(ring):
            continue                        # (a yard with houses in it; a kiosk may stand there)
        c = G[m].mean(axis=0)[None]
        if not any(points_in_polygon(c, o)[0] and any(points_in_polygon(c, np.asarray(q, float)[:, :2])[0] for q in h)
                   for o, h in around):
            continue                        # (not cut out of a paved area)
        out.append(Square(ring, G[m], [G[k] for k in sorted(group)]))
    return out


def _outside(P, ring):
    """Distance of points to a polygon, 0 inside."""
    a, b = ring, np.roll(ring, -1, axis=0)
    d = np.full(len(P), np.inf)
    for p, q in zip(a, b):
        v = q - p
        t = np.clip(((P - p) @ v) / max(float(v @ v), 1e-9), 0, 1)
        d = np.minimum(d, np.hypot(*(P - p - t[:, None] * v).T))
    d[points_in_polygon(P, ring)] = 0.0
    return d


class Levelled:
    """A height model with the squares put on their planes; everything else is the model itself."""

    def __init__(self, dem, squares):
        self.dem = dem
        for s in squares:
            c = s.hull.mean(axis=0)
            rim = []
            for p, q in zip(s.hull, np.roll(s.hull, -1, axis=0)):
                n = max(1, int(np.hypot(*(q - p)) / 2.0))
                rim.append(p + (q - p) * (np.arange(n) / n)[:, None])
            P = np.concatenate(rim)
            out = (P - c) / np.maximum(np.hypot(*(P - c).T), 1e-9)[:, None]
            P = np.concatenate([P + out * r for r in (2.0, 4.0, 6.0)])
            z = np.asarray(dem.sample(P[:, 0], P[:, 1]), float)
            ok = np.isfinite(z)
            M = np.column_stack([P - c, np.ones(len(P))])
            for _ in range(6):               # (walls, ramps and stairs beside the place do not tilt it)
                k = np.linalg.lstsq(M[ok], z[ok], rcond=None)[0]
                r = np.abs(M @ k - z)
                ok = np.isfinite(z) & (r < max(0.15, 2.0 * float(np.median(r[ok]))))
            s.plane = (c, k)
        self.squares = [s for s in squares if np.hypot(*s.plane[1][:2]) <= SLOPE]

    def __getattr__(self, name):
        if name.startswith("__") or name == "dem":
            raise AttributeError(name)
        return getattr(self.dem, name)

    def sample(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        z = np.array(self.dem.sample(x, y), float)
        for s in self.squares:
            lo, hi = s.hull.min(axis=0) - BLEND, s.hull.max(axis=0) + BLEND
            m = (x >= lo[0]) & (x <= hi[0]) & (y >= lo[1]) & (y <= hi[1])
            if not m.any():
                continue
            P = np.column_stack([x[m], y[m]])
            w = np.clip(1.0 - _outside(P, s.hull) / BLEND, 0, 1)
            w = w * w * (3 - 2 * w)
            c, k = s.plane
            z[m] = (1 - w) * z[m] + w * ((P - c) @ k[:2] + k[2])
        return z


def paint(ortho: dict, squares, log=print) -> int:
    """The middle of every square as gravel in the ground texture (in place)."""
    from PIL import Image, ImageDraw, ImageFilter

    from ..sources import imagery
    from . import paved as P
    from .railways import _gravel
    done = 0
    for s in squares:
        lo, hi = s.middle.min(axis=0), s.middle.max(axis=0)
        for (i, j), img in list(ortho.items()):
            if img is None or (i + 1) * P.TILE < lo[0] or i * P.TILE > hi[0] or (j + 1) * P.TILE < lo[1] or j * P.TILE > hi[1]:
                continue
            w = img.width
            pad = int(round(w * imagery.PAD))
            k = (w - 2 * pad) / P.TILE
            q = [(pad + (x - i * P.TILE) * k, w - pad - (y - j * P.TILE) * k) for x, y in s.middle]
            m = Image.new("L", (w, w), 0)
            ImageDraw.Draw(m).polygon(q, fill=255)
            m = np.asarray(m.filter(ImageFilter.GaussianBlur(max(1, w // 512)))).astype(np.float32)[..., None] / 255
            a = np.asarray(img.convert("RGB")).astype(np.float32) / 255
            g = np.clip(_gravel(w, seed=11) * np.array([1.28, 1.24, 1.16]), 0, 1)       # light path gravel
            ortho[(i, j)] = Image.fromarray(np.clip((a * (1 - m) + g * m) * 255 + 0.5, 0, 255).astype(np.uint8))
        done += 1
    if done:
        log(f"Squares: {done} levelled, paved, gravel in the middle")
    return done


def floors(ortho: dict, rings, log=print) -> int:
    """The ground under houses as a plain grey floor. The aerial photo shows the roof there: through a passage or an
    arcade one saw roofs and gardens lying on the floor inside (user feedback). In place; returns tiles."""
    from PIL import Image, ImageDraw

    from ..sources import imagery
    from . import paved as P
    cells: dict = {}
    for r in rings:
        r = np.asarray(r, float)[:, :2]
        if len(r) < 3:
            continue
        a, b = np.floor((r.min(axis=0) - 2) / P.TILE).astype(int), np.floor((r.max(axis=0) + 2) / P.TILE).astype(int)
        for i in range(a[0], b[0] + 1):
            for j in range(a[1], b[1] + 1):
                cells.setdefault((i, j), []).append(r)
    done = 0
    for (i, j), rs in cells.items():
        img = ortho.get((i, j))
        if img is None:
            continue
        w = img.width
        pad = int(round(w * imagery.PAD))
        k = (w - 2 * pad) / P.TILE
        m = Image.new("L", (w, w), 0)
        d = ImageDraw.Draw(m)
        for r in rs:
            d.polygon([(pad + (x - i * P.TILE) * k, w - pad - (y - j * P.TILE) * k) for x, y in r.tolist()], fill=255)
        on = np.asarray(m) > 0
        if not on.any():
            continue
        a = np.asarray(img.convert("RGB")).copy()
        rng = np.random.default_rng((i * 73856093 ^ j * 19349663) & 0xFFFFFFFF)
        a[on] = np.clip(rng.normal(92, 7, int(on.sum())), 60, 125).astype(np.uint8)[:, None]
        ortho[(i, j)] = Image.fromarray(a)
        done += 1
    if done:
        log(f"Buildings: plain floor under houses on {done} tiles")
    return done
