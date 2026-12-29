"""Traffic infrastructure from OSM and the cadastral survey: yellow zebra crossings, give-way and stop
lines with their signs, speed and place-name signs (Ortstafel), traffic lights with a light cycle,
raised traffic islands with bollards, street lamps.

Everything is visual (no collision) except island kerbs, which are drivable kerbs like the sidewalks.
Traffic light lamps get one material per junction, signal group and colour (tl_<j>_<g>_<colour>);
the in-game app irlmap_traffic switches their glow by the cycle in data/irlmap_traffic.json."""

from __future__ import annotations

import math
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..mesh import Mesh, triangulate, signed_area
from . import roads as R

PAINT = 0.015            # paint lies this far above the road triangles (no z-fighting at distance)
ZEBRA_BAR, ZEBRA_LEN = 0.5, 3.5
BUS_LEN, BUS_ZIG, BUS_BAND, BUS_LINE = 24.0, 1.5, 1.0, 0.15   # Swiss bus stop: yellow zigzag (SSV 6.17)
SIGN_H = 2.1             # lower edge of a sign plate above the ground
SIGN = 0.7               # sign plate size
LAMP_EVERY = 32.0
LAMP_H = 7.5
ISLAND_KERB = 0.12
TL_CYCLE = 60.0          # seconds; see _phases
PLACE_KINDS = ("city", "town", "village", "suburb", "hamlet")

# sign atlas (4 x 4 cells of 256 px): index -> drawing
SIGN_CELLS = {"give_way": 0, "stop": 1, "crossing": 2, "keep_right": 3, "end": 4,
              20: 5, 30: 6, 40: 7, 50: 8, 60: 9, 70: 10, 80: 11, 100: 12, 120: 13, "tram": 14, "back": 15}


def _font(size, bold=True):
    for name in (("arialbd.ttf", "arial.ttf") if bold else ("arial.ttf",)):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def sign_atlas() -> Image.Image:
    """1024 x 1024 RGB: Swiss signs (SSV) on a light grey background."""
    img = Image.new("RGB", (1024, 1024), (150, 152, 155))
    d = ImageDraw.Draw(img)
    red, white, blue, black = (200, 16, 30), (246, 246, 242), (0, 82, 160), (20, 20, 20)

    def cell(k):
        x, y = (k % 4) * 256, (k // 4) * 256
        return x, y
    # give way: inverted triangle, red border
    x, y = cell(0)
    d.polygon([(x + 12, y + 30), (x + 244, y + 30), (x + 128, y + 236)], fill=red)
    d.polygon([(x + 52, y + 54), (x + 204, y + 54), (x + 128, y + 186)], fill=white)
    # stop: red octagon, white STOP
    x, y = cell(1)
    c, r = (x + 128, y + 128), 118
    d.polygon([(c[0] + r * math.cos(math.radians(22.5 + 45 * k)), c[1] + r * math.sin(math.radians(22.5 + 45 * k)))
               for k in range(8)], fill=red)
    f = _font(78)
    d.text(c, "STOP", font=f, fill=white, anchor="mm")
    # pedestrian crossing: blue square, white triangle, black walker
    x, y = cell(2)
    d.rectangle([x + 10, y + 10, x + 246, y + 246], fill=blue)
    d.polygon([(x + 128, y + 34), (x + 226, y + 214), (x + 30, y + 214)], fill=white)
    d.ellipse([x + 118, y + 92, x + 140, y + 114], fill=black)
    d.line([(x + 128, y + 116), (x + 120, y + 160), (x + 104, y + 196)], fill=black, width=9)
    d.line([(x + 120, y + 160), (x + 142, y + 196)], fill=black, width=9)
    d.line([(x + 106, y + 136), (x + 146, y + 132)], fill=black, width=8)
    for k in range(5):     # the zebra under it
        d.rectangle([x + 62 + k * 28, y + 200, x + 74 + k * 28, y + 212], fill=black)
    # keep right: blue disc, white arrow down-right
    x, y = cell(3)
    d.ellipse([x + 10, y + 10, x + 246, y + 246], fill=blue)
    d.line([(x + 82, y + 82), (x + 166, y + 166)], fill=white, width=26)
    d.polygon([(x + 186, y + 186), (x + 186, y + 110), (x + 110, y + 186)], fill=white)
    # end of restrictions (used for "Ende Hoechstgeschwindigkeit"): white disc, grey diagonal
    x, y = cell(4)
    d.ellipse([x + 10, y + 10, x + 246, y + 246], fill=white, outline=black, width=4)
    d.line([(x + 60, y + 196), (x + 196, y + 60)], fill=(90, 90, 90), width=24)
    for v, k in SIGN_CELLS.items():
        if isinstance(v, int):
            x, y = cell(k)
            d.ellipse([x + 8, y + 8, x + 248, y + 248], fill=red)
            d.ellipse([x + 36, y + 36, x + 220, y + 220], fill=white)
            d.text((x + 128, y + 132), str(v), font=_font(104 if v < 100 else 84), fill=black, anchor="mm")
    # tram stop: blue plate, the front of a white tram
    x, y = cell(14)
    d.rectangle([x, y, x + 255, y + 255], fill=blue)
    d.line([(x + 98, y + 34), (x + 158, y + 34)], fill=white, width=8)
    d.line([(x + 128, y + 34), (x + 128, y + 56)], fill=white, width=8)
    d.rounded_rectangle([x + 72, y + 54, x + 184, y + 206], radius=22, fill=white)
    d.rounded_rectangle([x + 88, y + 84, x + 168, y + 142], radius=8, fill=blue)
    for k in (100, 156):
        d.ellipse([x + k - 9, y + 164, x + k + 9, y + 182], fill=blue)
    d.line([(x + 60, y + 224), (x + 196, y + 224)], fill=white, width=8)
    x, y = cell(15)
    d.rectangle([x, y, x + 255, y + 255], fill=(138, 140, 142))
    return img


def place_atlas(names) -> Image.Image:
    """1024 x 1024: per place two rows of 1024 x 128: Ortstafel (blue, white name) and Ortsende (red bar)."""
    img = Image.new("RGB", (1024, 1024), (0, 82, 160))
    d = ImageDraw.Draw(img)
    for k, name in enumerate(names[:4]):
        for end in (0, 1):
            y = (2 * k + end) * 128
            d.rectangle([0, y, 1023, y + 127], fill=(0, 82, 160))
            d.rectangle([6, y + 6, 1017, y + 121], outline=(246, 246, 242), width=6)
            size = 92
            while size > 30 and d.textlength(name, font=_font(size)) > 940:
                size -= 4
            d.text((512, y + 66), name, font=_font(size), fill=(246, 246, 242), anchor="mm")
            if end:
                d.line([(40, y + 118), (984, y + 10)], fill=(200, 16, 30), width=16)
    return img


def bollard_texture() -> Image.Image:
    """Swiss island bollard: yellow with black chevron bands."""
    img = Image.new("RGB", (64, 256), (240, 190, 20))
    d = ImageDraw.Draw(img)
    for k in range(4):
        y = 40 + k * 52
        d.polygon([(0, y), (64, y - 18), (64, y), (0, y + 18)], fill=(25, 25, 25))
    return img


# -- helpers ---------------------------------------------------------------------------------------
def _face(mesh, mat, pts, want, uv):
    """A quad or a triangle, wound to face `want`."""
    if len(pts) == 4:
        R._face(mesh, mat, pts, want, uv)
        return
    a, b, c = (np.asarray(p, float) for p in pts)
    n = np.cross(b - a, c - a)
    if np.dot(n, want) < 0:
        pts, uv, n = list(pts)[::-1], list(uv)[::-1], -n
    n = n / max(np.linalg.norm(n), 1e-9)
    mesh.add_tri(mat, tuple(tuple(p) for p in pts), tuple(n), tuple(uv))


def surface_at(roads, index, xy, skip=()):
    """Top drivable surface height at points (n, 2) (NaN off every carriageway) and the road index."""
    xy = np.atleast_2d(np.asarray(xy, float))
    z = np.full(len(xy), np.nan)
    who = np.full(len(xy), -1)
    lo, hi = xy.min(axis=0) - 1, xy.max(axis=0) + 1
    for ri, si in index.near(lo[0], lo[1], hi[0], hi[1]):
        r = roads[ri]
        if ri in skip or r.z is None or r.tunnel or not (r.keep[si] or r.keep[si + 1]):
            continue
        t, dist, off = R._project(xy, r.pts[si], r.pts[si + 1])
        hw = r.hw if r.flare is None else r.hw + r.flare[si] * (1 - t) + r.flare[si + 1] * t
        on = dist <= hw
        cut = getattr(r, "cut", None)
        if cut is not None and len(cut) == len(r.pts):
            # (beside a road at another level the ribbon ends at the level wall: nothing drawn beyond)
            on &= (off >= max(cut[si, 0], cut[si + 1, 0]) - 0.05) & (off <= min(cut[si, 1], cut[si + 1, 1]) + 0.05)
        if not on.any():
            continue
        zs = r.surface_z(si, t, off)
        better = on & ~(zs <= z)          # (NaN-safe: the higher surface wins)
        z[better], who[better] = zs[better], ri
    return z, who


GROUND = None        # terrain height (x, y) for it
SPACE = None         # overhead.Space of this build: what stands over a pole (set by the pipeline)
_POLES = []          # poles placed so far in this build (signals, signs, lamps, place signs)
POLE_GAP = 1.4       # m: no pole within this of another (a signal head stood inside a sign plate)


def _free(p, gap=POLE_GAP):
    return not _POLES or min(float(np.hypot(*(np.asarray(q) - p))) for q in _POLES) >= gap


def _claim(p):
    _POLES.append(np.asarray(p, float).copy())


def _clear(roads, index, p, margin=0.5, z=None, height=3.4):
    """True when p is off every built carriageway (incl. bridges and junction flares) by `margin`:
    no pole ever stands on a road (a lamp of one carriageway stood in the lane of its twin), and no
    other pole of ours stands within POLE_GAP (two signs or a signal and a sign inside each other)."""
    if not _free(np.asarray(p, float)):
        return False
    if SPACE is not None:              # (decks over it, other levels, tracks: on the built triangles)
        if z is None:
            z = GROUND(*np.asarray(p, float)[:2]) if GROUND is not None else None
        if z is not None and not SPACE.free(p, float(z), float(z) + height, margin):
            return False
    reach = 15.0
    for ri, si in index.near(p[0] - reach, p[1] - reach, p[0] + reach, p[1] + reach):
        r = roads[ri]
        if r.z is None or r.tunnel or not (r.keep[si] or r.keep[si + 1]):
            continue
        t, dist, _ = R._project(p[None], r.pts[si], r.pts[si + 1])
        hw = r.hw if r.flare is None else r.hw + r.flare[si] * (1 - t[0]) + r.flare[si + 1] * t[0]
        if dist[0] < hw + margin:
            return False
    return True


def _ground(ground, x, y):
    g = ground(x, y)
    return float(g) if g is not None else None


def _at(roads, index, ground, p):
    """Height to stand a pole on at p: road surface if on one, else the terrain."""
    z, _ = surface_at(roads, index, p[None])
    if np.isfinite(z[0]):
        return float(z[0])
    g = _ground(ground, *p)
    return g


def _pole(mesh, p, z0, z1, w=0.07, mat="rs_metal"):
    corners = [p + np.array(o) * w / 2 for o in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    for a, b in zip(corners, corners[1:] + corners[:1]):
        mid = (a + b) / 2 - p
        _face(mesh, mat, [(*a, z0), (*b, z0), (*b, z1), (*a, z1)], (mid[0], mid[1], 0.0),
              [(0, 0), (0.05, 0), (0.05, 1), (0, 1)])


def _plate(mesh, mat, centre, z, facing, w, h, uv, back="rs_metal"):
    """Sign plate: centre (x, y) on the pole, lower edge z, front towards facing (unit xy)."""
    f = np.asarray(facing, float)
    s = np.array([-f[1], f[0]])          # to the right as seen by someone looking at the front
    c = np.asarray(centre, float) + f * 0.05
    a, b = c - s * w / 2, c + s * w / 2
    u0, v0, u1, v1 = uv
    q = [(*a, z), (*b, z), (*b, z + h), (*a, z + h)]
    _face(mesh, mat, q, (f[0], f[1], 0.0), [(u0, v1), (u1, v1), (u1, v0), (u0, v0)])
    _face(mesh, back, q, (-f[0], -f[1], 0.0), [(0, 0), (0.05, 0), (0.05, 0.05), (0, 0.05)])


def _ngon(n, r, rot=0.0):
    return [(128 + r * math.cos(math.radians(rot + 360.0 * k / n)), 128 + r * math.sin(math.radians(rot + 360.0 * k / n)))
            for k in range(n)]


# outline of each sign in its 256 px atlas cell (as drawn in sign_atlas): Swiss signs are round,
# triangular or octagonal; a square plate showed the grey atlas background around them
SHAPES = {"give_way": [(12, 30), (244, 30), (128, 236)],
          "stop": _ngon(8, 118, 22.5),
          "crossing": [(10, 10), (246, 10), (246, 246), (10, 246)],
          "keep_right": _ngon(20, 118), "end": _ngon(20, 118)}


def sign_shape(cell):
    """Outline (pixel coordinates in the cell, y down) of the sign drawn in atlas cell `cell`."""
    if cell in SHAPES:
        return SHAPES[cell]
    if isinstance(cell, int):           # speed limit: red ring
        return _ngon(20, 120)
    return [(0, 0), (256, 0), (256, 256), (0, 256)]


def _shaped_plate(mesh, mat, centre, z, facing, size, k, shape, back="rs_metal"):
    """A sign plate cut to its outline (fan from the centre), lower edge of the cell at z."""
    f = np.asarray(facing, float)
    s = np.array([-f[1], f[0]])
    c = np.asarray(centre, float) + f * 0.05
    x0, y0 = (k % 4) * 0.25, (k // 4) * 0.25

    def vert(px, py, back_=0.0):
        xy = c - f * back_ + s * (px / 256.0 - 0.5) * size
        return (float(xy[0]), float(xy[1]), float(z + (1.0 - py / 256.0) * size))

    def uv(px, py):
        return (x0 + 0.25 * px / 256.0, y0 + 0.25 * py / 256.0)
    cx = sum(p[0] for p in shape) / len(shape)
    cy = sum(p[1] for p in shape) / len(shape)
    for a, b in zip(shape, shape[1:] + shape[:1]):
        tri = [vert(cx, cy), vert(*a), vert(*b)]
        _face(mesh, mat, tri, (f[0], f[1], 0.0), [uv(cx, cy), uv(*a), uv(*b)])
        # the back 2 cm behind the front (on the same plane it won the depth test from the front)
        _face(mesh, back, [vert(cx, cy, 0.02), vert(*a, 0.02), vert(*b, 0.02)], (-f[0], -f[1], 0.0),
              [(0, 0), (0.05, 0), (0.05, 0.05)])


def _cell_uv(k):
    x, y = (k % 4) * 0.25, (k // 4) * 0.25
    return (x + 0.004, y + 0.004, x + 0.246, y + 0.246)


def sign_post(mesh, roads, index, ground, p, facing, cells):
    """A pole at p with sign plates (atlas cells, top first) facing `facing`; moved up to 3 m along
    the road when another pole stands there."""
    p = np.asarray(p, float)
    along = np.array([facing[1], -facing[0]], float)
    for shift in (0.0, 1.5, -1.5, 3.0, -3.0):
        if _clear(roads, index, p + along * shift, 0.3):
            p = p + along * shift
            break
    else:
        return False
    _claim(p)
    z0 = _at(roads, index, ground, p)
    if z0 is None:
        return False
    top = z0 + SIGN_H + SIGN * len(cells) + 0.1 * (len(cells) - 1)
    _pole(mesh, p, z0 - 0.3, top)
    z = top - SIGN
    for c in cells:
        _shaped_plate(mesh, "rs_sign", p, z, facing, SIGN, SIGN_CELLS[c], sign_shape(c))
        z -= SIGN + 0.1
    return True


class DrawnSurface:
    """Heights of the road meshes exactly as they are written (R.ribbons: five points across, laid
    onto the more important road at junctions), not of the ideal surface: paint computed from the
    ideal surface floated a few centimetres over the real triangles in junction mouths, on banked
    curves and across the crown (painted lines "flying" over the road)."""
    CELL = 4.0

    def __init__(self, roads, index, meshes=None):
        tris = []
        meshes = meshes if meshes is not None else (m for _, _, m in R.ribbons(roads, index=index))
        self.meshes = list(meshes)
        for mesh in self.meshes:
            for part in mesh.parts.values():
                if part.indices:
                    P = np.asarray(part.positions, float)
                    tris.append(P[np.asarray(part.indices, int)])
        self.T = np.concatenate(tris) if tris else np.zeros((0, 3, 3))
        self.cells = {}
        lo = np.floor(self.T[:, :, :2].min(axis=1) / self.CELL).astype(int)
        hi = np.floor(self.T[:, :, :2].max(axis=1) / self.CELL).astype(int)
        for k in range(len(self.T)):
            for cx in range(lo[k, 0], hi[k, 0] + 1):
                for cy in range(lo[k, 1], hi[k, 1] + 1):
                    self.cells.setdefault((cx, cy), []).append(k)

    def height(self, pts, near=None):
        """Highest road triangle over each point (NaN where there is none); with near (heights), the
        triangle closest to that height: paint of a street under a bridge stays on that street (a
        zebra hung in the air between the bridge deck and the road below)."""
        pts = np.atleast_2d(np.asarray(pts, float))
        near = None if near is None else np.broadcast_to(np.asarray(near, float), (len(pts),))
        out = np.full(len(pts), np.nan)
        keys = np.floor(pts / self.CELL).astype(int)
        for i, key in enumerate(map(tuple, keys)):
            ids = self.cells.get(key)
            if not ids:
                continue
            T = self.T[ids]
            a, b, c = T[:, 0], T[:, 1], T[:, 2]
            v0, v1, v2 = b[:, :2] - a[:, :2], c[:, :2] - a[:, :2], pts[i] - a[:, :2]
            den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
            ok = np.abs(den) > 1e-12
            den = np.where(ok, den, 1.0)
            u = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
            v = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
            inside = ok & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
            if inside.any():
                z = a[:, 2] + u * (b[:, 2] - a[:, 2]) + v * (c[:, 2] - a[:, 2])
                z = z[inside]
                if near is not None and np.isfinite(near[i]) and len(z) > 1:
                    # (of two ribbons on top of each other at a fork the upper one is seen: a stop line
                    # laid on the lower one came out in pieces)
                    best = z[np.argmin(np.abs(z - near[i]))]
                    out[i] = z[z - best < 0.25].max()
                else:
                    out[i] = z.max()
        return out


_DRAWN = {}
_PAVE = None      # the finished paving as a DrawnSurface while build() runs (paint on squares under bridges)


def _drawn(roads, index):
    key = (id(roads), id(index))
    if key not in _DRAWN:
        _DRAWN.clear()
        _DRAWN[key] = DrawnSurface(roads, index)
    return _DRAWN[key]


PAINT_SPREAD = 0.3   # m: paint whose heights leave a plane by more than this would hang between two levels


def _laid(roads, index, pts, near):
    """Drawn road (else finished paving) height under each point, the level closest to near."""
    z = _drawn(roads, index).height(pts, near=near)
    if _PAVE is not None and np.isnan(z).any():
        zp = _PAVE.height(pts, near=near)
        z = np.where(np.isnan(z), zp, z)
    return z


def _slope_span(pts, z):
    """Height range a plane through the points explains (a sloping street is no second level)."""
    if len(z) < 3:
        return 0.0
    A = np.c_[pts, np.ones(len(pts))]
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    fit = A @ coef
    return float(np.ptp(fit))


PAINT_GRADE = 0.25   # a plane through paint points steeper than this spans two levels (a deck and the street)


def _plane_grade(pts, z):
    if len(z) < 3:
        return 0.0
    A = np.c_[pts, np.ones(len(pts))]
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    return float(np.hypot(coef[0], coef[1]))


def _plane_residual(pts, z):
    if len(z) < 3:
        return 0.0
    A = np.c_[pts, np.ones(len(pts))]
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    return float(np.abs(A @ coef - z).max())


def _paint_quad(mesh, mat, roads, index, corners, sub=3, across=2, level=None):
    """A painted quad (4 xy corners: a b along one end, d c the other) laid on the road meshes as
    drawn, subdivided along its length and across it (it follows the crown and the junction laying).
    level: height of the road it belongs to (the stop line of a street under a bridge lay across the bridge)."""
    a, b, c, d = (np.asarray(p, float) for p in corners)
    sub = max(sub, int(np.ceil(np.linalg.norm(d - a) / 1.0)))
    across = max(across, int(np.ceil(np.linalg.norm(b - a) / 1.0)))
    grid = np.array([[(a + (d - a) * k / sub) * (1 - j / across) + (b + (c - b) * k / sub) * (j / across)
                      for j in range(across + 1)] for k in range(sub + 1)])
    pts = grid.reshape(-1, 2)
    z2 = np.full(len(pts), float(level)) if level is not None else surface_at(roads, index, pts)[0]
    z = _laid(roads, index, pts, z2)
    if level is not None and not (np.abs(z - level) < 1.5).all():
        return False
    fin = np.isfinite(z)
    # (a plane may "explain" points on two levels: half of a quad on a deck, half on the street below
    # gave a steep plane and paint hanging half way between them; road surfaces are never that steep)
    if fin.any() and (np.ptp(z[fin]) > PAINT_SPREAD + _slope_span(pts[fin], z[fin])
                      or (np.ptp(z[fin]) > PAINT_SPREAD and _plane_grade(pts[fin], z[fin]) > PAINT_GRADE)):
        # points on two levels (a bridge over the street): stay on the lower one, never in between
        z = _laid(roads, index, pts, np.full(len(pts), np.nanmin(z)))
        fin = np.isfinite(z)
    if not fin.all():
        if not fin.any():
            z = z2
        else:
            ref = np.median(z[fin])
            ok = np.isfinite(z2) & (np.abs(z2 - ref) < PAINT_SPREAD)
            if not ok[~fin].all():
                return False                 # (the fallback is another level: paint would hang in the air)
            z = np.where(fin, z, z2)
        if np.isnan(z).any():
            return False
    if _plane_residual(pts, z) > PAINT_SPREAD or (np.ptp(z) > PAINT_SPREAD and _plane_grade(pts, z) > PAINT_GRADE):
        return False
    Z = (z + PAINT).reshape(sub + 1, across + 1)
    for k in range(sub):
        for j in range(across):
            q = [(*grid[k, j], Z[k, j]), (*grid[k, j + 1], Z[k, j + 1]),
                 (*grid[k + 1, j + 1], Z[k + 1, j + 1]), (*grid[k + 1, j], Z[k + 1, j])]
            _face(mesh, mat, q, (0, 0, 1), [(j / across, k / sub), ((j + 1) / across, k / sub),
                                            ((j + 1) / across, (k + 1) / sub), (j / across, (k + 1) / sub)])
    return True


def _nearest_road(roads, index, p, reach=6.0, marked_only=False):
    """(road index, segment, t, dist, off) of the nearest drawn carriageway to p, or None."""
    best = None
    for ri, si in index.near(p[0] - reach, p[1] - reach, p[0] + reach, p[1] + reach):
        r = roads[ri]
        if r.z is None or r.tunnel or not (r.keep[si] or r.keep[si + 1]) or (marked_only and not r.marked):
            continue
        t, dist, off = R._project(p[None], r.pts[si], r.pts[si + 1])
        if dist[0] < reach and (best is None or dist[0] - r.hw < best[3] - roads[best[0]].hw):
            best = (ri, si, float(t[0]), float(dist[0]), float(off[0]))
    return best


def _dir(r, si):
    d = r.pts[si + 1] - r.pts[si]
    return d / max(np.linalg.norm(d), 1e-9)


# -- elements --------------------------------------------------------------------------------------
def _join_zebras(mesh, roads, index, done, new, reach=9.0):
    """The bars between two halves of one crossing: a street with tram tracks in its middle is two carriageways,
    and the zebra stopped at the tracks (user feedback)."""
    c, d, hw, ln, level = new
    left = np.array([-d[1], d[0]])
    for c1, d1, hw1, _, level1 in done:
        off, al = float((c1 - c) @ left), float((c1 - c) @ d)
        gap = abs(off) - hw - hw1
        if abs(d @ d1) < 0.94 or not 0.6 < gap < reach or abs(level1 - level) > 0.6 or abs(al) > 5.0:
            continue
        sg = np.sign(off)
        k = max(1, int(round((gap + 0.5) / 1.0)) - 1)
        for j in range(k):
            o = hw + 0.5 + (gap - 1.0 - ZEBRA_BAR) * (j / (k - 1) if k > 1 else 0.5)
            f = (o + ZEBRA_BAR / 2 + 0.0) / abs(off)
            a = c + left * sg * o + d * (al * f - ln / 2)
            _paint_quad(mesh, "rs_paint_yellow", roads, index, [a, a + left * sg * ZEBRA_BAR,
                        a + left * sg * ZEBRA_BAR + d * ln, a + d * ln], sub=2, level=level + (level1 - level) * f)


def _crossing(roads, index, tags, p):
    """(road, segment, t, length along the road) of the zebra painted for an OSM node, or None."""
    if tags.get("highway") != "crossing" and "crossing" not in tags:
        return None
    cr = tags.get("crossing", "")
    marks = tags.get("crossing:markings", "")
    if cr in ("unmarked", "no", "informal") or marks in ("no",) or cr == "traffic_signals" and not marks:
        return None
    hit = _nearest_road(roads, index, p, reach=4.0)
    if hit is None:
        return None
    ri, si, t, dist, off = hit
    r = roads[ri]
    if r.surface != "asphalt" or dist > r.hw or r.priority < 3:
        return None
    return ri, si, t, ZEBRA_LEN if r.width < 9 else 4.0


def mark_crossings(roads, index, nodes) -> int:
    """Tell the roads where their zebras will be (Road.zebras), before the lines are assigned."""
    n = 0
    for nid, tags, p in nodes or []:
        hit = _crossing(roads, index, tags, p)
        if hit is None:
            continue
        ri, si, t, ln = hit
        d = np.linalg.norm(np.diff(roads[ri].pts, axis=0), axis=1)
        roads[ri].zebras.append((float(d[:si].sum() + d[si] * t), ln / 2))
        n += 1
    return n


def _zebras(mesh, roads, index, ground, nodes, out=None):
    """out: list that gets (centre, direction of the road, length along the road) per painted crossing."""
    n = 0
    done = []
    for nid, tags, p in nodes:
        hit = _crossing(roads, index, tags, p)
        if hit is None:
            continue
        ri, si, t, ln = hit
        r = roads[ri]
        d = _dir(r, si)
        left = np.array([-d[1], d[0]])
        c = r.pts[si] + (r.pts[si + 1] - r.pts[si]) * t
        hw = r.hw - 0.3
        k = int((2 * hw + 0.5) // 1.0)
        start = -hw + (2 * hw - (k * 1.0 - 0.5)) / 2
        ok = False
        for j in range(k):
            o0 = start + j * 1.0
            a = c + left * o0 - d * ln / 2
            q = [a, a + left * ZEBRA_BAR, a + left * ZEBRA_BAR + d * ln, a + d * ln]
            ok |= _paint_quad(mesh, "rs_paint_yellow", roads, index, q, sub=2, level=r.z[si] + (r.z[si + 1] - r.z[si]) * t)
        if ok:
            n += 1
            level = r.z[si] + (r.z[si + 1] - r.z[si]) * t
            _join_zebras(mesh, roads, index, done, (c, d, hw, ln, level))
            done.append((c, d, hw, ln, level))
            if out is not None:
                out.append((c, d, ln))
            # crossing signs on both sides, facing the traffic that comes towards the crossing
            for sgn in (1.0, -1.0):
                if r.oneway and sgn < 0:
                    continue
                pp = c + left * (-sgn) * (r.hw + 0.9) - d * sgn * (ln / 2 + 0.6)
                sign_post(mesh, roads, index, ground, pp, -d * sgn, ["crossing"])
    return n


def _is_bus_stop(tags):
    return tags.get("highway") == "bus_stop" or (tags.get("public_transport") == "platform" and tags.get("bus") == "yes")


def _bus_stops(mesh, roads, index, nodes, ground=None):
    """Bus stops: on the carriageway the yellow zigzag line along the kerb (SSV 6.17), BUS_LEN long,
    on the side of the road the stop node lies on (right of the way's direction if it is on the line
    itself). No "H" sign: that plate is not used in Switzerland (user feedback, round 17); the stop is
    marked by its shelter (barriers._shelter) and the zigzag."""
    n = 0
    done = []
    for nid, tags, p in nodes:
        if not _is_bus_stop(tags):
            continue
        hit = _nearest_road(roads, index, p, reach=9.0)
        if hit is None:
            continue
        ri, si, t, dist, off = hit
        r = roads[ri]
        if r.surface != "asphalt" or r.priority < 3 or r.ring or r.bridge or dist > r.hw + 6.0:
            continue
        side = 1.0 if off > 0.3 else -1.0          # +1: left of the way's direction
        c = si + t
        if any(rj == ri and sd == side and abs(cc - c) < BUS_LEN for rj, cc, sd in done):
            continue                                # (stop and platform nodes of the same stop)
        done.append((ri, c, side))
        a, b = c - BUS_LEN / 2, c + BUS_LEN / 2
        if a < 0 or b > len(r.pts) - 1 or not r.keep[int(a):int(np.ceil(b)) + 1].all():
            continue
        f = np.arange(a, b + 1e-6, BUS_ZIG)
        k = np.arange(len(r.pts))
        P = np.column_stack([np.interp(f, k, r.pts[:, 0]), np.interp(f, k, r.pts[:, 1])])
        D = np.column_stack([np.interp(f, k, r.dirs()[:, 0]), np.interp(f, k, r.dirs()[:, 1])])
        L = np.column_stack([-D[:, 1], D[:, 0]])
        fl = np.interp(f, k, r.flare) if r.flare is not None else 0.0
        edge = r.hw + fl - 0.3                      # along the kerb as built (widened parts too)
        o = side * np.where(np.arange(len(f)) % 2 == 0, edge, edge - BUS_BAND)
        V = P + L * o[:, None]
        ok = False
        for q0, q1 in zip(V[:-1], V[1:]):
            d = q1 - q0
            nrm = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-9) * BUS_LINE / 2
            ok |= _paint_quad(mesh, "rs_paint_yellow", roads, index, [q0 - nrm, q0 + nrm, q1 + nrm, q1 - nrm], sub=1)
        if ok:
            n += 1
    return n


def _mouths(roads, index):
    """(road, point index, direction into the junction, owner road) where a road runs into a more
    important MARKED road (a main road): give-way lines go there."""
    out = []
    for ri, r in enumerate(roads):
        if r.z is None or r.ring or r.bridge or r.marked or r.keep is None or r.priority < 2 or len(r.pts) < 4:
            continue
        if r.surface != "asphalt":
            continue
        for run in R._runs(r.keep):
            if run.stop - run.start < 2:
                continue
            for at, inside in ((run.start, run.start > 0), (run.stop - 1, run.stop < len(r.pts))):
                if not inside:
                    continue
                step = -1 if at == run.start else 1
                probe = r.pts[min(max(at + step * 3, 0), len(r.pts) - 1)]
                hit = _nearest_road(roads, index, probe, reach=12.0)
                if hit is None or hit[0] == ri or not roads[hit[0]].marked:
                    continue
                o = roads[hit[0]]
                if hit[3] > o.hw + 1.0:
                    continue
                d = r.pts[at] - r.pts[at - step]
                d = d / max(np.linalg.norm(d), 1e-9)
                out.append((ri, at, d, hit[0]))
    return out


def _giveway(mesh, roads, index, ground, nodes, out=None):
    """Wartelinie (white dashes) and the give-way sign where a side road meets a main road; STOP line
    and sign where OSM has a stop node. out: list that gets [x, y, dx, dy, "stop"|"give_way"] per line
    (centre of the line, travel direction of the traffic that waits) for the traffic cars."""
    stops = [p for _, t, p in nodes if t.get("highway") == "stop"]
    signed = [p for _, t, p in nodes if t.get("highway") in ("give_way", "stop")]
    n = 0
    for ri, at, d, oj in _mouths(roads, index):
        r, o = roads[ri], roads[oj]
        # Swiss rules: without a sign the right-before-left rule applies and nothing is painted. A
        # Wartelinie is there where OSM has a give-way or stop sign, and where a street meets a
        # main road (Hauptstrasse, secondary and up). Never at driveways and service ways: their
        # two short dashes beside the main road made no sense.
        mouth = r.pts[at]
        sign_here = any(np.linalg.norm(mouth - q) < 25 for q in signed)
        if r.kind in ("service", "track") or r.width < 4.0:
            continue
        if not sign_here and not (o.priority >= 7 and r.priority >= 4):
            continue
        # back from the end until the point is clear of the owner's carriageway
        i, step = at, (1 if np.dot(d, r.pts[at] - r.pts[max(at - 1, 0)]) >= 0 else -1)
        for _ in range(30):
            hit = _nearest_road(roads, index, r.pts[i], reach=o.hw + 3)
            if hit is None or hit[0] != oj or hit[3] > o.hw + 0.6:
                break
            j = i - step
            if j < 0 or j >= len(r.pts):
                break
            i = j
        p = r.pts[i]
        left = np.array([-d[1], d[0]])
        stop = any(np.linalg.norm(p - s) < 20 for s in stops)
        # with a centre line the Wartelinie covers the own lane; without one (most side streets)
        # it runs across the whole carriageway (SSV 6.13): half a line looked like stray dashes
        span = (r.hw - 0.3) if (r.marked and not r.oneway) else (2 * r.hw - 0.6)
        base = p - left * (r.hw - 0.3)
        if stop:
            q = [base, base + left * span, base + left * span - d * 0.5, base - d * 0.5]
            _paint_quad(mesh, "rs_paint", roads, index, q, sub=1, level=r.z[i])
        else:
            k = max(int((span + 0.5) // 1.0), 1)     # whole dashes, centred across the span
            first = (span - (k - 0.5)) / 2
            for s0 in first + np.arange(k) * 1.0:
                s1 = min(s0 + 0.5, span)
                a, b = base + left * s0, base + left * s1
                _paint_quad(mesh, "rs_paint", roads, index, [a, b, b - d * 0.3, a - d * 0.3], sub=1, level=r.z[i])
        sp = p - left * (r.hw + 0.9) - d * 2.0
        sign_post(mesh, roads, index, ground, sp, -d, ["stop" if stop else "give_way"])
        if out is not None:
            mid = base + left * (span / 2)
            out.append([round(float(mid[0]), 2), round(float(mid[1]), 2), round(float(d[0]), 4),
                        round(float(d[1]), 4), "stop" if stop else "give_way"])
        n += 1
    return n


def _speed_value(v):
    if not v:
        return None
    v = str(v)
    named = {"CH:urban": 50, "CH:rural": 80, "CH:motorway": 120, "CH:trunk": 100, "walk": 20}
    if v in named:
        return named[v]
    m = re.match(r"\s*(\d+)", v)
    return int(m.group(1)) if m else None


def _speed_and_places(mesh, roads, index, ground, places, min_run=80.0):
    """Speed signs where the legal limit changes along a street (roads.speed_limit: the maxspeed
    tag, else 50 in built-up areas and 80 outside, as the AI drives), for both directions; where it
    drops to 50 entering a village the place sign (Ortstafel) instead, where it rises leaving one
    the end-of-place sign (80 outside is the general limit and not signed again). Stretches shorter
    than min_run do not count (a lone house does not make a village)."""
    names = []
    n = 0
    for chain in R.chains(roads):
        rs = [roads[ri] for ri, _ in chain]
        if not any(r.marked or r.on_route for r in rs) or any(r.z is None for r in rs):
            continue
        P, V, D, T, owner = [], [], [], [], []
        for k, (ri, rev) in enumerate(chain):
            r = roads[ri]
            o = np.arange(len(r.pts))[::-1] if rev else np.arange(len(r.pts))
            if k:
                o = o[1:]
            lim = R.speed_limit(r)
            # a sign only where OSM has a number that differs from the general limit there (50 in
            # villages, 80 outside): the general limits are not signed (the default "80" was wrong)
            tag = R.parse_speed(r.maxspeed) if r.maxspeed and str(r.maxspeed)[:1].isdigit() else None
            urb = r.urban if r.urban is not None and len(r.urban) == len(r.pts) else np.zeros(len(r.pts), bool)
            T.append(np.where((tag is not None) & (lim != np.where(urb, 50.0, 80.0)), lim, 0.0)[o])
            P.append(r.pts[o])
            V.append(lim[o])
            D.append(r.dirs()[o] * (-1.0 if rev else 1.0))
            owner += [(ri, int(i)) for i in o]
        P, V, D, T = np.concatenate(P), np.concatenate(V), np.concatenate(D), np.concatenate(T)
        if len(P) < 4:
            continue
        s_ = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        # merge stretches shorter than min_run into the one before
        V = V.copy()
        changed = True
        while changed:
            changed = False
            starts = [0] + [k for k in range(1, len(V)) if V[k] != V[k - 1]] + [len(V)]
            for a, b in zip(starts[:-1], starts[1:]):
                if a > 0 and s_[b - 1] - s_[a] < min_run:
                    V[a:b] = V[a - 1]
                    changed = True
                    break
        for k in [k for k in range(1, len(V)) if V[k] != V[k - 1]]:
            ri, i = owner[k]
            road = roads[ri]
            if road.keep is not None and not road.keep[i]:
                continue
            for sgn, v_new, v_old, signed in ((1.0, V[k], V[k - 1], T[k]), (-1.0, V[k - 1], V[k], T[k - 1])):
                if road.oneway and sgn < 0:
                    continue
                dd = D[k] * sgn
                left = np.array([-dd[1], dd[0]])
                pos = P[k] + dd * 6.0 - left * (road.hw + 1.0)
                walk = 2.0 if (road.sidewalk in ("both", "right", "left") or road.urban is not None
                               and len(road.urban) > i and road.urban[i]) else 0.0
                v_new, v_old = int(v_new), int(v_old)
                if v_new == 50 and v_old >= 60 and places:
                    pk = _place_for(places, P[k], names)
                    if pk is not None and _place_sign(mesh, roads, index, ground, pos, -dd, pk, end=False,
                                                      base=P[k] + dd * 6.0, right=-left, hw=road.hw + walk):
                        n += 1
                        continue
                if v_old == 50 and v_new >= 60 and places:
                    pk = _place_for(places, P[k], names)
                    if pk is not None and _place_sign(mesh, roads, index, ground, pos, -dd, pk, end=True,
                                                      base=P[k] + dd * 6.0, right=-left, hw=road.hw + walk):
                        n += 1
                        if v_new == 80:
                            continue
                cell = v_new if (v_new in SIGN_CELLS and signed == v_new) else None
                if cell is not None and sign_post(mesh, roads, index, ground, pos + dd * 4.0, -dd, [cell]):
                    n += 1
    return n, names


def _place_for(places, p, names):
    best = min(places, key=lambda pl: np.linalg.norm(pl[1] - p), default=None)
    if best is None or np.linalg.norm(best[1] - p) > 4000:
        return None
    if best[0] not in names:
        if len(names) >= 4:
            return None
        names.append(best[0])
    return names.index(best[0])


PLACE_W, PLACE_GAP = 2.0, 0.6     # place-name plate width; plate edge to the carriageway / footway


def _place_spot(roads, index, base, right, hw, along):
    """Where a 2 m place-name plate stands entirely beside the road: its inner edge PLACE_GAP beyond the
    carriageway (and footway), clear of every other carriageway and junction flare (the plate used to
    hang 1 m into the road). Tries further out and a few metres along the road; None if nowhere fits."""
    half = PLACE_W / 2
    for shift in (0.0, 3.0, -3.0, 6.0, 9.0):
        for extra in (0.0, 0.8, 1.6, 2.4):
            c = base + along * shift + right * (hw + PLACE_GAP + half + extra)
            if all(_clear(roads, index, c + right * o, PLACE_GAP) for o in (-half, 0.0, half)):
                return c
    return None


def _place_sign(mesh, roads, index, ground, p, facing, k, end, base=None, right=None, hw=None):
    if base is not None:
        p = _place_spot(roads, index, np.asarray(base, float), np.asarray(right, float), float(hw),
                        -np.asarray(facing, float))
        if p is None:
            return False
    z0 = _at(roads, index, ground, p)
    if z0 is None:
        return False
    w, h = PLACE_W, 0.5
    for off in (-0.85, 0.85):
        s = np.array([facing[1], -facing[0]])
        _claim(p + s * off)
        _pole(mesh, p + s * off, z0 - 0.3, z0 + 2.0 + h)
    row = 2 * k + (1 if end else 0)
    _plate(mesh, "rs_places", p, z0 + 2.0, facing, w, h, (0.0, row / 8 + 0.002, 1.0, (row + 1) / 8 - 0.002))
    return True


# -- traffic lights ------------------------------------------------------------------------------------
def _phases(j_offset):
    """Swiss cycle (s) for groups a and b: green, amber 3, red, red+amber 1 (before green)."""
    return {"cycle": TL_CYCLE, "offset": j_offset,
            "a": {"green": [0, 26], "amber": [26, 29], "red": [29, 59], "redamber": [59, 60]},
            "b": {"green": [31, 54], "amber": [54, 57], "red": [57, 90], "redamber": [30, 31]}}


def _head(mesh, p, z, facing, jid, grp):
    """Signal head: black housing with red, amber and green lamps (own materials, switched in game)."""
    f = np.asarray(facing, float)
    s = np.array([f[1], -f[0]])
    w, dpt, h = 0.32, 0.22, 0.95
    c = p + f * 0.12
    corners = [c - s * w / 2, c + s * w / 2, c + s * w / 2 - f * dpt, c - s * w / 2 - f * dpt]
    for a, b in zip(corners, corners[1:] + corners[:1]):
        mid = (a + b) / 2 - (c - f * dpt / 2)
        _face(mesh, "rs_tl_body", [(*a, z), (*b, z), (*b, z + h), (*a, z + h)], (mid[0], mid[1], 0.0),
              [(0, 0), (1, 0), (1, 1), (0, 1)])
    _face(mesh, "rs_tl_body", [(*q, z + h) for q in corners], (0, 0, 1), [(0, 0), (1, 0), (1, 1), (0, 1)])
    for k, colour in enumerate(("red", "amber", "green")):
        zc = z + h - 0.17 - k * 0.3
        cc = c + f * 0.006
        pts = [cc + s * 0.11 * math.cos(a) for a in np.linspace(0, 2 * math.pi, 9)[:-1]]
        ring = [(*(cc + s * 0.11 * math.cos(a)), zc + 0.11 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 9)[:-1]]
        mat = f"tl_{jid}_{grp}_{colour}"
        for i in range(1, 7):
            _face(mesh, mat, [ring[0], ring[i], ring[i + 1]], (f[0], f[1], 0.0), [(0.5, 0.5), (0.6, 0.6), (0.4, 0.6)])
        del pts


def _stop_back(c, dd, zebras):
    """How far behind the signal node c (against the travel direction dd) the stop line lies: 0.5 m, or
    1 m before a crossing painted at the node (the line lay across the yellow bars)."""
    back = 0.5
    for zc, zd, ln in zebras:
        v = zc - c
        a = float(v @ dd)
        if -8.0 < a < 4.0 and abs(float(v[0] * dd[1] - v[1] * dd[0])) < 2.5 and abs(float(zd @ dd)) > 0.8:
            back = max(back, ln / 2 + 1.0 - a)
    return back


def _signals(mesh, roads, index, ground, nodes, rng, zebras=()):
    """Traffic lights at OSM traffic_signals nodes, grouped into junctions (40 m) and two signal
    groups by direction. Returns the cycle config for the in-game app."""
    sig = [(t, p) for _, t, p in nodes if t.get("highway") == "traffic_signals"]
    if not sig:
        return {}
    pts = np.array([p for _, p in sig])
    jn = -np.ones(len(sig), int)
    nj = 0
    for i in range(len(sig)):
        if jn[i] >= 0:
            continue
        stack = [i]
        jn[i] = nj
        while stack:
            k = stack.pop()
            for m in np.flatnonzero((jn < 0) & (np.linalg.norm(pts - pts[k], axis=1) < 40)):
                jn[m] = nj
                stack.append(m)
        nj += 1
    config = {}
    heads = 0
    stops = []        # [x, y, dx, dy, junction, group]: stop lines for the traffic cars
    for j in range(nj):
        members = np.flatnonzero(jn == j)
        axis = None
        used = False
        for m in members:
            tags, p = sig[m]
            hit = _nearest_road(roads, index, p, reach=8.0)
            if hit is None:
                continue
            ri, si, t, dist, off = hit
            r = roads[ri]
            d = _dir(r, si)
            if axis is None:
                axis = d
            grp = "a" if abs(float(np.dot(d, axis))) > math.cos(math.radians(40)) else "b"
            dirtag = tags.get("traffic_signals:direction") or tags.get("direction", "")
            sides = [1.0, -1.0]
            if dirtag == "forward" or r.oneway:
                sides = [1.0]
            elif dirtag == "backward":
                sides = [-1.0]
            c = r.pts[si] + (r.pts[si + 1] - r.pts[si]) * t
            for sgn in sides:
                dd = d * sgn                         # travel direction of the traffic it stops
                left = np.array([-dd[1], dd[0]])
                pole = c - left * (r.hw + 0.8)
                for extra in (0.0, 0.8, 1.6, 2.4):     # (step out past a sidewalk or a twin carriageway)
                    if _clear(roads, index, pole - left * extra, 0.3):
                        pole = pole - left * extra
                        break
                else:
                    continue
                z0 = _at(roads, index, ground, pole)
                if z0 is None:
                    continue
                _claim(pole)
                _pole(mesh, pole, z0 - 0.3, z0 + 3.4, w=0.11, mat="rs_tl_body")
                _head(mesh, pole, z0 + 2.3, -dd, j, grp)
                # stop line across the lanes of this direction
                span = (2 * r.hw - 0.6) if r.oneway else (r.hw - 0.3)
                base = c - left * (r.hw - 0.3) - dd * _stop_back(c, dd, zebras)
                _paint_quad(mesh, "rs_paint", roads, index,
                            [base, base + left * span, base + left * span - dd * 0.4, base - dd * 0.4], sub=1,
                            level=r.z[si] + (r.z[si + 1] - r.z[si]) * t)
                mid = base + left * (span / 2)
                stops.append([round(float(mid[0]), 2), round(float(mid[1]), 2), round(float(dd[0]), 4),
                              round(float(dd[1]), 4), str(j), grp])
                heads += 1
                used = True
        if used:
            config[str(j)] = _phases(float(rng.uniform(0, TL_CYCLE)))
    return {"junctions": config, "heads": heads, "stops": [s for s in stops if s[4] in config]}


# -- islands ---------------------------------------------------------------------------------------
def _island_body(mesh, ring, base, area):
    """Kerb faces (granite) and top (grass when big enough, else concrete) of an island outline
    (counter-clockwise) standing on heights base."""
    base = np.asarray(base, float)
    if np.ptp(base) > 1.0:
        # heights from two levels (a bridge ramp above the island's road): the island stood as a
        # vertical green wall between them (Hardbrücke). It lies on the lower road.
        keep = base < base.min() + 0.8
        base = np.where(keep, base, float(np.median(base[keep])))
    top = base + ISLAND_KERB
    k = len(ring)
    for i in range(k):
        a, b = ring[i], ring[(i + 1) % k]
        e = b - a
        nrm = np.array([e[1], -e[0]])
        foot = nrm / max(1e-6, np.linalg.norm(nrm)) * 0.2           # slanted kerb (mountable, no wall)
        _face(mesh, "sw_curb", [(*(a + foot), base[i] - 0.01), (*(b + foot), base[(i + 1) % k] - 0.01),
                                (*b, top[(i + 1) % k]), (*a, top[i])], (nrm[0], nrm[1], 0.0),
              [(0, 0), (np.linalg.norm(e), 0), (np.linalg.norm(e), 0.2), (0, 0.2)])
    mat = "rs_island_lawn" if area > 12 else "rs_island"
    for i0, i1, i2 in triangulate(ring):
        p = [(*ring[i], top[i]) for i in (i0, i1, i2)]
        _face(mesh, mat, p, (0, 0, 1), [(ring[i][0] / 3, ring[i][1] / 3) for i in (i0, i1, i2)])
    return top


def _polyline(mesh, mat, surf, pts, w=0.15):
    for a, b in zip(pts[:-1], pts[1:]):
        _line(mesh, mat, surf, a, b, w)


class _Level:
    """The drawn roads as seen from one road: where a bridge passes over it, its own level counts (a traffic
    island of the street below lay as a grass strip across the bridge deck, Zuerich)."""

    def __init__(self, surf, r):
        self.surf, self.r = surf, r

    def height(self, pts, near=None):
        pts = np.atleast_2d(np.asarray(pts, float))
        i = np.hypot(pts[:, None, 0] - self.r.pts[None, :, 0], pts[:, None, 1] - self.r.pts[None, :, 1]).argmin(axis=1)
        z = self.surf.height(pts, near=self.r.z[i])
        return np.where(np.abs(z - self.r.z[i]) < 1.0, z, np.nan)


def _isles(mesh, roads, index, ground):
    """Traffic islands in a single carriageway (roads.island_room): the island itself on the centre
    line, aligned with the road, and the Swiss markings around it (SSV 6.20/6.21): a solid centre line
    before it, two boundary lines splitting around it with a hatched Sperrflaeche between them, edge
    lines along the widened carriageway, a bollard with the keep-right sign on each nose."""
    drawn = _drawn(roads, index)
    n = 0
    for ri, r in enumerate(roads):
        if not r.isles or r.z is None:
            continue
        surf = _Level(drawn, r)
        s_r = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(r.pts, axis=0), axis=1))]
        for isle in r.isles:
            s, xy, left, h, lines = R.isle_axis(r, isle)
            body = h > 0.05
            if body.sum() < 3:
                continue
            ring = np.concatenate([xy[body] - left[body] * h[body, None], (xy[body] + left[body] * h[body, None])[::-1]])
            z = surf.height(ring)
            if np.isnan(z).all():
                continue
            z = np.where(np.isnan(z), np.nanmedian(z), z)
            if signed_area(ring) < 0:
                ring, z = ring[::-1], z[::-1]
            top = _island_body(mesh, ring, z, abs(signed_area(ring)))
            # boundary lines around the island and the hatched area before/after it
            out = lines > 0.02
            for sg in (1.0, -1.0):
                _polyline(mesh, "rs_paint", surf, xy[out] + left[out] * (sg * lines[out])[:, None])
            for k in np.flatnonzero(~body & out)[::3]:       # hatching: diagonal bars every 1.5 m
                hk = lines[k] - 0.15
                if hk < 0.25:
                    continue
                d = np.array([left[k][1], -left[k][0]])
                _line(mesh, "rs_paint", surf, xy[k] - left[k] * hk - d * hk * 0.6,
                      xy[k] + left[k] * hk + d * hk * 0.6, 0.3)
            # solid centre line from the end of the road's own centre line to the split
            if r.marked:
                for lo, hi in ((isle[0] - R.ISLAND_TAPER, isle[0] - R.ISLAND_LINES),
                               (isle[1] + R.ISLAND_LINES, isle[1] + R.ISLAND_TAPER)):
                    ss = np.arange(max(lo, 0.0), min(hi, s_r[-1]) + 1e-6, 1.0)
                    if len(ss) >= 2:
                        _polyline(mesh, "rs_paint", surf, np.column_stack(
                            [np.interp(ss, s_r, r.pts[:, 0]), np.interp(ss, s_r, r.pts[:, 1])]))
            # edge lines along the widened carriageway where the road had them
            if isle[3]:
                ss = np.arange(max(isle[0] - R.ISLAND_TAPER, 0.0), min(isle[1] + R.ISLAND_TAPER, s_r[-1]) + 1e-6, 1.0)
                P = np.column_stack([np.interp(ss, s_r, r.pts[:, 0]), np.interp(ss, s_r, r.pts[:, 1])])
                D = np.column_stack([np.interp(ss, s_r, r.dirs()[:, 0]), np.interp(ss, s_r, r.dirs()[:, 1])])
                D /= np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-9)
                L = np.column_stack([-D[:, 1], D[:, 0]])
                fl = np.interp(ss, s_r, r.flare) if r.flare is not None else np.zeros(len(ss))
                for sg in (1.0, -1.0):
                    _polyline(mesh, "rs_paint", surf, P + L * (sg * (r.hw + fl - 0.3))[:, None])
            # bollard + keep-right sign on both noses, facing the traffic that comes towards it
            idx = np.flatnonzero(body)
            for k, face in ((idx[0] + 1, -1.0), (idx[-1] - 1, 1.0)):
                d = np.array([left[k][1], -left[k][0]])
                zz = float(np.nanmax(top)) if np.isfinite(top).any() else float(z[0]) + ISLAND_KERB
                _pole(mesh, xy[k], zz - 0.1, zz + 1.0, w=0.16, mat="rs_bollard")
                _shaped_plate(mesh, "rs_sign", xy[k], zz + 1.05, d * face, 0.6, SIGN_CELLS["keep_right"],
                              sign_shape("keep_right"))
            n += 1
    return n


LANE_CORE = 0.7     # m inside a carriageway edge that no surveyed island may reach into


def _in_lane(roads, index, ring):
    """Does an island polygon reach into the core of a driven lane (more than LANE_CORE inside the
    edge of any built road, junction rounding not counted)? Tested on its corners, edge midpoints
    and centre."""
    ring = np.asarray(ring, float)
    pts = np.concatenate([ring, 0.5 * (ring + np.roll(ring, -1, axis=0)), ring.mean(axis=0)[None]])
    lo, hi = pts.min(axis=0) - 15, pts.max(axis=0) + 15
    for ri, si in index.near(lo[0], lo[1], hi[0], hi[1]):
        r = roads[ri]
        if r.z is None or r.tunnel or not (r.keep[si] and r.keep[si + 1]):
            continue
        t, dist, _ = R._project(pts, r.pts[si], r.pts[si + 1])
        inside = (t > 0.0) & (t < 1.0) & (dist < r.hw - LANE_CORE)
        if inside.any():
            return True
    return False


ISLAND_STEP = 2.0       # m between the outline points of an island


def _dense(ring, step):
    """The outline with extra points, none further apart than step."""
    out = []
    for a, b in zip(ring, np.roll(ring, -1, axis=0)):
        k = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        out.extend(a + (b - a) * i / k for i in range(k))
    return np.array(out)


INSIDE = np.array([[1, 1, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4], [1, 1, 0], [1, 0, 1], [0, 1, 1],
                   [3, 1, 0], [1, 3, 0], [3, 0, 1], [1, 0, 3], [0, 3, 1], [0, 1, 3]], float)
INSIDE /= INSIDE.sum(axis=1, keepdims=True)


def _over_asphalt(ring, base, height, clear=0.04, most=0.2):
    """base raised where the asphalt drawn under the island (height(points, near)) comes through its top."""
    tri = np.array(triangulate(ring), int).reshape(-1, 3)
    if not len(tri):
        return base
    q = np.einsum("sk,tkd->tsd", INSIDE, ring[tri])
    top = np.einsum("sk,tk->ts", INSIDE, base[tri]) + ISLAND_KERB
    z = height(q.reshape(-1, 2), top.ravel()).reshape(top.shape)
    need = np.where(np.isfinite(z) & (np.abs(z - top) < 0.6), z + clear - top, 0.0).max(axis=1)
    lift = np.zeros(len(base))
    np.maximum.at(lift, tri.ravel(), np.repeat(np.clip(need, 0.0, most), 3))
    return base + lift


def _islands(mesh, roads, index, ground, av, ring_islands):
    if av is None:
        return 0
    from .trees import points_in_polygon
    n = 0
    rebuilt = [np.asarray(i[4]) for r in roads for i in r.isles]
    for outer, holes in av.polys.get("Verkehrsinsel", []):
        ring = np.asarray(outer, float)
        if len(ring) < 3:
            continue
        if np.allclose(ring[0], ring[-1]):
            ring = ring[:-1]
        area = abs(signed_area(ring))
        if area < 2.0 or area > 2500:
            continue
        c = ring.mean(axis=0)
        if any(np.linalg.norm(c - ic) < rin + 2.0 for ic, rin, _ in ring_islands):
            continue                         # roundabout centre: roadside._roundabouts builds it
        if any(np.linalg.norm(c - q) < 0.5 for q in rebuilt):
            continue                         # rebuilt aligned in its road (_isles)
        if _in_lane(roads, index, ring):
            continue                         # the survey polygon lies in a driven lane (one-way, bridge,
                                             # junction mouth): roads ran straight into such islands
        ring = _dense(ring, ISLAND_STEP)
        z, who = surface_at(roads, index, ring)
        if not np.isfinite(z).any():
            continue                         # not on a carriageway: a planted strip, terrain
        if signed_area(ring) < 0:
            ring = ring[::-1]
            z = z[::-1]
        zg = np.array([_ground(ground, *q) or np.nan for q in ring])
        base = np.where(np.isfinite(z), z, zg)
        if np.isnan(base).any():
            base = np.where(np.isnan(base), np.nanmedian(base), base)
        # (between the corners of a long island the asphalt as drawn stood above it: shreds of grass)
        seen = _laid(roads, index, ring, base)
        base = np.where(np.isfinite(seen) & (np.abs(seen - base) < 0.6), np.fmax(seen, base), base)
        base = _over_asphalt(ring, base, lambda q, near: _laid(roads, index, q, near))
        top = _island_body(mesh, ring, base, area)
        # bollard at both ends of the long axis
        cov = np.cov((ring - c).T)
        w, v = np.linalg.eigh(cov)
        ax = v[:, -1]
        proj = (ring - c) @ ax
        for end in (proj.argmin(), proj.argmax()):
            p = c + ax * proj[end] * 0.8
            zz = float(np.interp(0, [0], [top[end]]))
            _pole(mesh, p, zz - 0.1, zz + 1.0, w=0.16, mat="rs_bollard")
        n += 1
    return n


# -- parking -------------------------------------------------------------------------------------
STALL_W, STALL_L, AISLE = 2.5, 5.0, 6.0     # Swiss standard car park (VSS 40 291a, perpendicular)
BAY_W, BAY_L = 2.0, 6.0                       # parallel parking along the kerb
LINE_W = 0.12


PAINT_STEEP = 0.35      # no painted line climbs more than this: it would stand up from one level to another


def _one_level(pts, z):
    """Do the heights z at pts belong to one surface (no climb between neighbours that no road has)?"""
    d = np.linalg.norm(pts[:, None] - pts[None], axis=2)
    return bool((np.abs(z[:, None] - z[None]) <= PAINT_STEEP * d + 0.03).all())


def _line(mesh, mat, surf, a, b, w=LINE_W):
    """A painted line a -> b laid on the triangles of surf (a TriSurface/DrawnSurface). A line whose points
    lie on two levels is laid on the lower one, or left out: the lines of a car park under a bridge
    climbed upright to its deck (user feedback)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = float(np.linalg.norm(b - a))
    if L < 0.05:
        return False
    d = (b - a) / L
    n = np.array([-d[1], d[0]]) * w / 2
    k = max(1, int(np.ceil(L / 1.0)))
    pts = np.array([a + (b - a) * i / k for i in range(k + 1)])
    side = np.concatenate([pts - n, pts + n])
    z = surf.height(side)
    if np.isnan(z).any():
        return False
    if not _one_level(side, z):
        z = surf.height(side, near=np.full(len(side), z.min()))
        if np.isnan(z).any() or not _one_level(side, z):
            return False
    z = z + PAINT
    m = len(pts)
    for i in range(k):
        q = [(*side[i], z[i]), (*side[m + i], z[m + i]), (*side[m + i + 1], z[m + i + 1]), (*side[i + 1], z[i + 1])]
        _face(mesh, mat, q, (0, 0, 1), [(0, i / k), (1, i / k), (1, (i + 1) / k), (0, (i + 1) / k)])
    return True


def _min_rect(ring):
    """Minimum-area rectangle of a polygon: (centre, unit axis u along the long side, half sizes)."""
    best = None
    for a, b in zip(ring, np.roll(ring, -1, axis=0)):
        e = b - a
        L = np.linalg.norm(e)
        if L < 1e-6:
            continue
        u = e / L
        v = np.array([-u[1], u[0]])
        pu, pv = ring @ u, ring @ v
        area = (pu.max() - pu.min()) * (pv.max() - pv.min())
        if best is None or area < best[0]:
            best = (area, u, v, pu, pv)
    _, u, v, pu, pv = best
    if pu.max() - pu.min() < pv.max() - pv.min():
        u, v, pu, pv = v, -u, pv, -pu
    c = u * (pu.max() + pu.min()) / 2 + v * (pv.max() + pv.min()) / 2
    return c, u, v, (pu.max() - pu.min()) / 2, (pv.max() - pv.min()) / 2


def _parking(mesh, roads, index, areas, paved):
    """Parking stalls: outlines of mapped stalls (amenity=parking_space); rows of 2.5 x 5 m stalls
    with 6 m aisles in surface car parks (amenity=parking) that are about rectangular, laid on the
    paving; white bays along the kerb where OSM tags parallel street parking (parking:*). Returns
    (stalls, bays)."""
    from .trees import points_in_polygon
    stalls = bays = 0
    surf = None
    if paved is not None and getattr(paved, "mesh", None) is not None and not paved.mesh.is_empty():
        surf = DrawnSurface(None, None, meshes=[paved.mesh])
    road_surf = _drawn(roads, index)

    def height_any(pts, near=None):
        # (the level of the car park, not the deck or ramp that crosses above it)
        if near is not None:
            g = np.asarray(near, float)
        elif GROUND is not None:
            g = np.array([np.nan if v is None else float(v) for v in (GROUND(*p) for p in np.atleast_2d(pts))])
        else:
            g = np.full(len(pts), np.nan)
        z = surf.height(pts, near=g) if surf is not None else np.full(len(pts), np.nan)
        z = np.where(np.abs(z - g) > 1.5, np.nan, z)
        g = np.where(np.isnan(g), z, g)
        z2 = road_surf.height(pts, near=np.where(np.isnan(g), np.where(np.isnan(z), 0.0, z), g))
        z2 = np.where(np.abs(z2 - np.where(np.isnan(g), z2, g)) < 1.5, z2, np.nan)
        return np.where(np.isnan(z), z2, np.fmax(z, z2))

    class Both:
        height = staticmethod(height_any)

    for a in areas:
        t = a.tags
        if not a.outers:
            continue
        ring = np.asarray(a.outers[0], float)
        if len(ring) < 3:
            continue
        if t.get("amenity") == "parking_space":
            ok = False
            for p0, p1 in zip(ring, np.roll(ring, -1, axis=0)):
                ok |= _line(mesh, "rs_paint", Both, p0, p1)
            stalls += ok
            continue
        if t.get("amenity") != "parking" or t.get("parking", "surface") != "surface":
            continue
        area = 0.5 * abs(np.dot(ring[:, 0], np.roll(ring[:, 1], -1)) - np.dot(ring[:, 1], np.roll(ring[:, 0], -1)))
        if area < 250:
            continue
        c, u, v, hu, hv = _min_rect(ring)
        if area < 0.75 * 4 * hu * hv or hv < STALL_L:
            continue                           # not about rectangular: no guessed layout
        # rows across v: stall row, aisle, stall row, (stall row back to back), aisle ...
        pattern, y = [], -hv + 0.5
        while y + STALL_L <= hv - 0.5:
            pattern.append(y)                  # a row of stalls from y to y + STALL_L
            y += STALL_L
            if y + STALL_L <= hv - 0.5 and len(pattern) % 2 == 1:
                pattern.append(y)              # back to back
                y += STALL_L
            y += AISLE
        for y0 in pattern:
            xs = np.arange(-hu + 1.0, hu - 1.0 + 1e-6, STALL_W)
            for x in xs:
                p0 = c + u * x + v * y0
                p1 = p0 + v * STALL_L
                if points_in_polygon(np.array([p0, p1]), ring).all():
                    stalls += _line(mesh, "rs_paint", Both, p0, p1)
    # parallel parking along the kerb (parking:both / parking:left / parking:right = lane, or the
    # older parking:lane:* = parallel)
    for r in roads:
        if r.z is None or r.bridge or r.ring:
            continue
        tags = getattr(r, "parking", {}) or {}
        for side, sgn in (("left", 1.0), ("right", -1.0)):
            if tags.get(side) not in ("lane", "parallel", "street_side"):
                continue
            s_ = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(r.pts, axis=0), axis=1))]
            for at in np.arange(10.0, s_[-1] - 10.0 - BAY_L, BAY_L):
                i0, i1 = int(np.searchsorted(s_, at)), int(np.searchsorted(s_, at + BAY_L))
                if r.keep is not None and not r.keep[i0:i1 + 1].all():
                    continue
                if (r.flare is not None and r.flare[i0:i1 + 1].max() > 0.05):
                    continue
                l0 = np.array([-r.dirs()[i0][1], r.dirs()[i0][0]])
                l1 = np.array([-r.dirs()[i1][1], r.dirs()[i1][0]])
                e0, e1 = r.pts[i0] + l0 * sgn * (r.hw - 0.2), r.pts[i1] + l1 * sgn * (r.hw - 0.2)
                q0, q1 = e0 - l0 * sgn * BAY_W, e1 - l1 * sgn * BAY_W
                lv = _Level(road_surf, r)
                ok = _line(mesh, "rs_paint", lv, q0, q1)          # the long line
                ok &= _line(mesh, "rs_paint", lv, e0, q0)         # the ends
                _line(mesh, "rs_paint", lv, e1, q1)
                bays += ok
    return stalls, bays


# -- street lamps --------------------------------------------------------------------------------
def _lamps(mesh, roads, index, ground, building_rings, paved):
    from .roadside import _building_grid, _nearest_building
    grid, cell = _building_grid(building_rings)
    n = 0
    for ri, r in enumerate(roads):
        if r.z is None or r.bridge or r.ring or r.priority < 4 or r.surface != "asphalt" or len(r.pts) < 8:
            continue
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(r.pts, axis=0), axis=1))]
        if s[-1] < LAMP_EVERY:
            continue
        side = 1.0 if (ri % 2) else -1.0
        dirs = r.dirs()
        for at in np.arange(LAMP_EVERY / 2, s[-1] - 4, LAMP_EVERY):
            i = int(np.searchsorted(s, at))
            i = min(i, len(r.pts) - 1)
            if not r.keep[i] or (r.urban is not None and len(r.urban) == len(r.pts) and not r.urban[i]):
                continue                      # (no lamps beside a few barns on a pass road)
            d = dirs[i]
            left = np.array([-d[1], d[0]])
            walk = (getattr(r, "walks", {}) or {}).get(side, 0.0)
            p = r.pts[i] + left * side * (r.hw + walk + 0.6)
            near = _nearest_building(p[None], grid, cell, 25.0)
            if not np.isfinite(near).any() or near[0] > 25.0:
                continue                      # only in built-up areas
            z0 = _ground(ground, *p)
            if z0 is None or not _clear(roads, index, p, 0.4, z=z0, height=LAMP_H + 0.6):
                continue                      # (would stand on another road or in the deck above)
            if SPACE is not None and any(SPACE.ceiling([p - left * side * o], [z0], side=0.4)[0] < z0 + LAMP_H + 0.8
                                         for o in (0.8, 1.6, 2.3)):
                continue                      # (its arm would)
            _claim(p)
            _lamp(mesh, p, -left * side, d, z0)
            n += 1
    return n


def _lamp(mesh, p, out, along, z0):
    """Street lamp: a pole, an arm rising slightly over the road (a closed box, seen from every
    side) and a flat LED head hanging at its tip, housing all round and the light underneath."""
    out, along = np.asarray(out, float), np.asarray(along, float)
    zt = z0 + LAMP_H
    _pole(mesh, p, z0 - 0.3, zt + 0.1, w=0.14, mat="rs_metal")
    # arm: from the pole top 1.6 m out over the road, rising 0.25 m (in two pieces for a bend)
    pts = [(p, zt - 0.05), (p + out * 0.5, zt + 0.12), (p + out * 1.6, zt + 0.2)]
    for (a, za), (b, zb) in zip(pts[:-1], pts[1:]):
        e = b - a
        L = float(np.linalg.norm(e))
        dd = e / L
        nn = np.array([-dd[1], dd[0]]) * 0.03
        q0, q1 = [a - nn, a + nn], [b - nn, b + nn]
        for k, (u, v) in enumerate(((q0[0], q1[0]), (q0[1], q1[1]))):      # the two sides
            sgn = -1.0 if k == 0 else 1.0
            _face(mesh, "rs_metal", [(*u, za - 0.04), (*v, zb - 0.04), (*v, zb + 0.04), (*u, za + 0.04)],
                  (nn[0] * sgn, nn[1] * sgn, 0.0), [(0, 0), (1, 0), (1, 0.05), (0, 0.05)])
        for zz, nz in ((0.04, 1.0), (-0.04, -1.0)):                       # top and bottom
            _face(mesh, "rs_metal", [(*q0[0], za + zz), (*q1[0], zb + zz), (*q1[1], zb + zz), (*q0[1], za + zz)],
                  (0, 0, nz), [(0, 0), (1, 0), (1, 0.05), (0, 0.05)])
    # head: 0.65 m x 0.3 m, 0.1 m thick, at the arm's tip
    tip, zh = p + out * 1.6, zt + 0.2
    c = tip + out * 0.25
    hl, hw = out * 0.33, along * 0.15
    q = [c - hl - hw, c + hl - hw, c + hl + hw, c - hl + hw]
    zb, zu = zh - 0.1, zh + 0.04
    for a, b in zip(q, q[1:] + q[:1]):
        m = (a + b) / 2 - c
        _face(mesh, "rs_tl_body", [(*a, zb), (*b, zb), (*b, zu), (*a, zu)], (m[0], m[1], 0.0),
              [(0, 0), (1, 0), (1, 1), (0, 1)])
    _face(mesh, "rs_tl_body", [(*v, zu) for v in q], (0, 0, 1), [(0, 0), (1, 0), (1, 1), (0, 1)])
    inner = [c + (v - c) * 0.85 for v in q]
    _face(mesh, "rs_lamp", [(*v, zb - 0.005) for v in inner], (0, 0, -1), [(0, 0), (1, 0), (1, 1), (0, 1)])
    _face(mesh, "rs_tl_body", [(*v, zb) for v in q], (0, 0, -1), [(0, 0), (1, 0), (1, 1), (0, 1)])


def build(roads, index, ground, nodes, av, building_rings, paved, places, log=print, seed=11, areas=()):
    """(Mesh, traffic light config, place names in the place-sign atlas)."""
    global _PAVE
    mesh = Mesh()
    rng = np.random.default_rng(seed)
    nodes = nodes or []
    _PAVE = None
    _POLES.clear()
    if paved is not None and getattr(paved, "mesh", None) is not None and not paved.mesh.is_empty():
        _PAVE = DrawnSurface(None, None, meshes=[paved.mesh])
    crossed = []
    zebras = _zebras(mesh, roads, index, ground, nodes, out=crossed)
    buses = _bus_stops(mesh, roads, index, nodes, ground)
    yields = []
    tl = _signals(mesh, roads, index, ground, nodes, rng, crossed) or {}     # (first: signals win the pole places)
    lines = _giveway(mesh, roads, index, ground, nodes, out=yields)
    signs, names = _speed_and_places(mesh, roads, index, ground, places or [])
    tl["yields"] = yields
    islands = _islands(mesh, roads, index, ground, av, R.islands(roads)) + _isles(mesh, roads, index, ground)
    lamps = _lamps(mesh, roads, index, ground, building_rings, paved)
    stalls, bays = _parking(mesh, roads, index, areas or [], paved)
    log(f"Parking: {stalls} stall lines in car parks, {bays} bays along the kerb")
    log(f"Traffic: {zebras} zebra crossings, {buses} bus stop markings, {lines} give-way/stop lines, {signs} speed/place signs, "
        f"{tl.get('heads', 0)} signal heads at {len(tl.get('junctions', {}))} junctions, {islands} traffic islands, "
        f"{lamps} street lamps")
    _PAVE = None
    return mesh, tl, names
