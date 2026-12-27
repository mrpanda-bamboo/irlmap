"""Buildings: OSM footprints extruded to walls, with gable or flat roofs, and real facade details
(windows, doors, shutters, sills, balconies, plinth, eave boards, chimneys)."""

from __future__ import annotations

import math
import re
import zlib

import numpy as np

from .. import parallel
from .. import textures as tex
from ..geo import TILE
from ..mesh import Mesh, clean_ring, face_normal, min_area_rect, signed_area, triangulate
from . import closed
from . import roads as roads_mod

FLOOR_H = 3.0
HOUSE_TYPES = {"house", "detached", "semidetached_house", "residential", "farm", "yes",
               "terrace", "bungalow", "cabin", "chalet", "hut", "barn", "farm_auxiliary",
               "shed", "garage", "stable", "allotment_house"}
# sheet metal walls with ribbon windows: halls only (shops and offices of an old town looked like sheds)
METAL = {"industrial", "warehouse", "manufacture", "hangar"}
INDUSTRIAL = {"industrial", "warehouse", "manufacture", "hangar", "commercial", "retail",
              "office", "supermarket", "service", "transportation"}
SKIP = {"roof", "carport", "ruins", "no", "construction_site"}
SMALL = {"garage", "garages", "shed", "carport", "hut", "kiosk"}
BUNKER_H = 3.2       # military bunkers: low bare concrete blocks, no windows or roof tiles


def _bunker(tags) -> bool:
    return (tags.get("building") == "bunker" or tags.get("military") == "bunker"
            or "bunker_type" in tags)

# Facade details are real geometry placed per wall: they only go where they fit completely (clear
# of corners, eaves and the gable slope), so nothing is cut off. Detail materials start with
# "irl_d_" and are exported as separate meshes with a shorter view range.
PLINTH_H = 0.45      # stone base up to just above the ground floor level
WIN = {               # window variant -> (width, height, sill above floor)
    0: (1.10, 1.40, 0.95), 1: (1.10, 1.45, 0.90), 2: (1.50, 1.55, 0.80), 3: (1.00, 2.20, 0.05)}
CORNER = 1.0          # clear wall between a corner and the nearest window (or shutter)
PANEL_OFF = 0.07      # windows and doors this far in front of the wall (3.5 cm flickered on uneven walls)
PLANE_SPREAD = 0.12   # 3D facade pieces further apart than this across the wall get no openings
EAVE_GAP = 0.40       # clear wall between a window head and the eave


def _num(v):
    m = re.match(r"\s*([0-9]+(?:[.,][0-9]+)?)", str(v)) if v is not None else None
    return float(m.group(1).replace(",", ".")) if m else None


def _heights(tags, kind, area):
    """(eave height, pitched?) above ground."""
    levels = _num(tags.get("building:levels"))
    height = _num(tags.get("height"))
    roof = tags.get("roof:shape")
    pitched = roof in ("gabled", "hipped", "half-hipped", "gambrel", "mansard", "saltbox") or (
        roof is None and kind in HOUSE_TYPES and area < 600)
    if roof == "flat":
        pitched = False
    if height and 2 < height < 300:
        eave = height - (2.5 if pitched else 0)
    elif levels:
        eave = levels * FLOOR_H + 0.3
    elif kind in ("garage", "shed", "garages", "carport", "hut", "kiosk"):
        eave = 2.6
    elif kind in ("apartments", "dormitory", "hotel"):
        eave = 4 * FLOOR_H + 0.3
    elif kind in INDUSTRIAL:
        eave = 8.0 if kind in ("industrial", "warehouse", "manufacture", "hangar") else 10.0
    elif kind in ("church", "cathedral", "chapel"):
        eave = 12.0
    elif area > 600:
        eave = 9.0
    else:
        eave = 2 * FLOOR_H + 0.3
    return max(2.4, eave), pitched


def _variant(oid, salt, n):
    return zlib.crc32(f"{oid}/{salt}".encode()) % n


def _wall_material(kind, oid):
    if kind == "parking":
        return "irl_wall_parking"
    if kind in METAL:
        return "irl_wall_ind"
    return f"irl_wall_{_variant(oid, 'wall', len(tex.FACADES))}"


def _add_facing(mesh, mat, pts, want, uv):
    """Add a planar polygon (3 or 4 points) oriented so its normal points along `want`."""
    n = face_normal(pts[0], pts[1], pts[2])
    if np.dot(n, want) < 0:            # (from the same corner: both sides of a sheet split along one diagonal)
        pts, uv, n = [pts[0], *pts[:0:-1]], [uv[0], *uv[:0:-1]], -n
    if len(pts) == 3:
        mesh.add_tri(mat, pts, n, uv)
    else:
        mesh.add_quad(mat, pts, n, uv)


def _walls(mesh, mat, ring, z0, z1, zfloor, plinth=True):
    """Vertical walls along a counter-clockwise ring: a stone plinth up to just above the ground
    floor, plaster above (texture: 4 m x 4 m)."""
    k = len(ring)
    zp = zfloor + PLINTH_H if plinth else z0
    for i in range(k):
        a, b = ring[i], ring[(i + 1) % k]
        d = b - a
        ln = float(np.hypot(*d))
        if ln < 1e-3:
            continue
        n = (d[1] / ln, -d[0] / ln, 0.0)
        for m, za, zb in (("irl_plinth", z0, min(zp, z1)), (mat, max(z0, zp), z1)):
            if zb - za < 1e-3:
                continue
            p = [(a[0], a[1], za), (b[0], b[1], za), (b[0], b[1], zb), (a[0], a[1], zb)]
            v0, v1 = (za - zfloor) / 4.0, (zb - zfloor) / 4.0
            mesh.add_quad(m, p, n, [(0, v0), (ln / 4.0, v0), (ln / 4.0, v1), (0, v1)])


# -- facade details ------------------------------------------------------------------

def _box(mesh, mat, base, t, n, w, d, h, top=True, bottom=True):
    """Box standing on a wall: base = (x, y, z) at the wall, width w along t, depth d out along n,
    height h. The back face (against the wall) is left out."""
    t, n = np.asarray(t, float), np.asarray(n, float)
    c = np.array(base[:2], float)
    z0, z1 = base[2], base[2] + h
    p = {(i, j): c + t * a + n * b for i, a in ((0, -w / 2), (1, w / 2)) for j, b in ((0, 0.0), (1, d))}

    def side(p0, p1):
        return [(p0[0], p0[1], z0), (p1[0], p1[1], z0), (p1[0], p1[1], z1), (p0[0], p0[1], z1)]

    _add_facing(mesh, mat, side(p[(0, 1)], p[(1, 1)]), (n[0], n[1], 0.0), [(0, 0), (w, 0), (w, h), (0, h)])
    _add_facing(mesh, mat, side(p[(0, 0)], p[(0, 1)]), (-t[0], -t[1], 0.0), [(0, 0), (d, 0), (d, h), (0, h)])
    _add_facing(mesh, mat, side(p[(1, 1)], p[(1, 0)]), (t[0], t[1], 0.0), [(0, 0), (d, 0), (d, h), (0, h)])
    for flag, z, want in ((top, z1, (0, 0, 1)), (bottom, z0, (0, 0, -1))):
        if flag:
            pts = [(*p[(0, 0)], z), (*p[(1, 0)], z), (*p[(1, 1)], z), (*p[(0, 1)], z)]
            _add_facing(mesh, mat, pts, want, [(0, 0), (w, 0), (w, d), (0, d)])


def _panel(mesh, mat, a, t, n, x, z, w, h, off, uv):
    """Flat quad on a wall: x = centre along the wall from a, z = bottom, off = distance out."""
    p0 = a + t * (x - w / 2) + n * off
    p1 = a + t * (x + w / 2) + n * off
    pts = [(p0[0], p0[1], z), (p1[0], p1[1], z), (p1[0], p1[1], z + h), (p0[0], p0[1], z + h)]
    _add_facing(mesh, mat, pts, (n[0], n[1], 0.0), uv)


def _atlas_uv(k, count):
    u0, u1 = k / count, (k + 1) / count
    return [(u0, 0), (u1, 0), (u1, 1), (u0, 1)]


def _columns(ln, w, pitch):
    """Window centres along a wall of length ln (w = window plus shutters), evenly spread and
    clear of both corners."""
    room = ln - 2 * CORNER - w
    if room < 0:
        return [ln / 2] if ln >= w + 1.2 else []
    k = int(room // pitch) + 1
    if k == 1:
        return [ln / 2]
    return list(np.linspace(CORNER + w / 2, ln - CORNER - w / 2, k))


def _bar(mesh, mat, p, q, rows):
    """A thin moulding from p to q (on the wall): rows of (offset vector, normal) across it, neighbours share
    their vertices, so the edge between two faces is shaded round. 6 vertices where a box takes 20: the
    stone frames of the windows alone were 329 MB in Zuerich."""
    part = mesh.part(mat)
    base = len(part.positions)
    p, q = np.asarray(p, float), np.asarray(q, float)
    ln = float(np.linalg.norm(q - p))
    v = 0.0
    for k, (off, nn) in enumerate(rows):
        if k:
            v += float(np.linalg.norm(np.subtract(off, rows[k - 1][0])))
        nn = np.asarray(nn, float) / np.linalg.norm(nn)
        for e, u in ((p, 0.0), (q, ln)):
            part.positions.append(tuple(map(float, e + off)))
            part.normals.append(tuple(map(float, nn)))
            part.uvs.append((u, v))
    P = part.positions
    for k in range(len(rows) - 1):
        i = base + 2 * k
        for tri in ((i, i + 1, i + 3), (i, i + 3, i + 2)):
            a, b, c = (np.asarray(P[j]) for j in tri)
            want = np.asarray(part.normals[i]) + np.asarray(part.normals[i + 2])
            part.indices.append(tri if np.dot(np.cross(b - a, c - a), want) > 0 else (tri[0], tri[2], tri[1]))


def _sill(mesh, c, t, n, w, d=0.11, h=0.06):
    """Window sill: front and top, closed at both ends."""
    N, U, T = np.array([n[0], n[1], 0.0]), np.array([0.0, 0.0, 1.0]), np.array([t[0], t[1], 0.0])
    p, q = np.asarray(c, float) - T * w / 2, np.asarray(c, float) + T * w / 2
    _bar(mesh, "irl_d_stone", p, q, [(N * d, N), (N * d + U * h, N + U), (U * h, U)])
    for e, s in ((p, -1.0), (q, 1.0)):
        mesh.add_tri("irl_d_stone", [e + U * h, e + N * d + U * h, e + N * d], T * s, [(0, h), (d, h), (d, 0)])


def _window(mesh, a, t, n, x, z, variant, shutter, w=None, h=None):
    w0, h0, _ = WIN[variant]
    w, h = w or w0, h or h0
    _panel(mesh, "irl_d_window", a, t, n, x, z, w, h, PANEL_OFF, _atlas_uv(variant, tex.WINDOW_VARIANTS))
    if variant != 3:   # stone sill
        _sill(mesh, (*(a + t * x), z - 0.06), t, n, w + 0.14)
    if variant in (0, 1):   # stone lintel and side frames (Gewaende) of the classic windows
        N, U, T = np.array([n[0], n[1], 0.0]), np.array([0.0, 0.0, 1.0]), np.array([t[0], t[1], 0.0])
        c = np.array([*(a + t * x), z + h])
        e = T * (w / 2 + 0.07)
        _bar(mesh, "irl_d_stone", c - e, c + e, [(0 * N, -U), (N * 0.10, N - U), (N * 0.10 + U * 0.10, N + 0.5 * U)])
        for side in (-1, 1):
            foot = np.array([*(a + t * (x + side * w / 2)), z])
            _bar(mesh, "irl_d_stone", foot, foot + U * h,
                 [(N * 0.10, N), (N * 0.10 + T * side * 0.07, N + T * side), (T * side * 0.07, T * side)])
    if shutter is not None and variant in (0, 1):
        uv = _atlas_uv(shutter, len(tex.SHUTTERS))
        for side in (-1, 1):
            _panel(mesh, "irl_d_shutter", a, t, n, x + side * (w * 0.75 + 0.07), z, w / 2, h, PANEL_OFF + 0.03, uv)


def _door(mesh, a, t, n, x, zfloor, variant, w=1.05, h=2.15, canopy=True):
    _panel(mesh, "irl_d_door", a, t, n, x, zfloor, w, h, PANEL_OFF, _atlas_uv(variant, tex.DOOR_VARIANTS))
    if canopy:
        _box(mesh, "irl_d_stone", (*(a + t * x), zfloor + h + 0.25), t, n, w + 0.7, 0.9, 0.10)
    # Doorstep; also covers the gap where the ground slopes away from the house.
    _box(mesh, "irl_d_stone", (*(a + t * x), zfloor - 0.30), t, n, w + 0.5, 0.45, 0.32, bottom=False)


def _balcony(mesh, a, t, n, x, zf):
    bw, bd, rh = 2.8, 1.4, 1.0
    centre = a + t * x
    _box(mesh, "irl_d_stone", (*centre, zf - 0.18), t, n, bw, bd, 0.18)
    front = centre + n * (bd - 0.03)
    sides = [(front - t * bw / 2, front + t * bw / 2, n, bw)]
    for sg in (-1, 1):
        q0 = centre + t * sg * (bw / 2 - 0.02)
        sides.append((q0, q0 + n * (bd - 0.03), t * sg, bd))
    for p0, p1, out, ln in sides:   # thin railings: both faces
        pts = [(p0[0], p0[1], zf), (p1[0], p1[1], zf), (p1[0], p1[1], zf + rh), (p0[0], p0[1], zf + rh)]
        for sgn in (1, -1):
            _add_facing(mesh, "irl_d_railing", pts, (sgn * out[0], sgn * out[1], 0.0),
                        [(0, 0), (ln, 0), (ln, 1), (0, 1)])


def _facade(mesh, a, b, zfloor, ze, style, door_x=None, balconies=False, industrial=False):
    """Openings on one wall from a to b (counter-clockwise ring: outside is to the right)."""
    d = b - a
    ln = float(np.hypot(*d))
    if ln < 2.0:
        return
    t = d / ln
    n = np.array([t[1], -t[0]])
    if industrial:   # ribbon windows and a gate
        z = zfloor + max(1.2, min(3.0, (ze - zfloor) * 0.45))
        hgt = min(1.4, ze - EAVE_GAP - z)
        if hgt > 0.6 and ln > 6:
            k = max(1, int((ln - 2 * CORNER) // 3.2))
            for x in np.linspace(CORNER + 1.5, ln - CORNER - 1.5, k) if k > 1 else [ln / 2]:
                _window(mesh, a, t, n, x, z, 2, None, w=2.8, h=hgt)
        if door_x is not None and ln > 5:
            _door(mesh, a, t, n, door_x, zfloor, 2, w=min(4.0, ln - 2 * CORNER),
                  h=min(4.0, ze - zfloor - 0.6), canopy=False)
        return
    _, shutter, variant = style
    w, h, sill = WIN[variant]
    pitch = 3.4 if variant != 2 else 4.2
    cols = _columns(ln, w * (2.0 if shutter is not None else 1.0), pitch)
    room = ze - EAVE_GAP - zfloor - sill - h          # head room left above the first window
    floors = int(room // FLOOR_H) + 1 if room >= 0 else 0
    door_col = int(np.argmin([abs(c - door_x) for c in cols])) if door_x is not None and cols else None
    for f in range(floors):
        zf = zfloor + f * FLOOR_H
        for ci, x in enumerate(cols):
            if f == 0 and ci == door_col:
                _door(mesh, a, t, n, x, zfloor, 0 if shutter is not None else 1)
            elif balconies and f >= 1 and ci % 2 == 0 and zf + WIN[3][1] < ze - EAVE_GAP:
                _window(mesh, a, t, n, x, zf + WIN[3][2], 3, None)
                _balcony(mesh, a, t, n, x, zf)
            else:
                _window(mesh, a, t, n, x, zf + sill, variant, shutter)
    if door_x is not None and door_col is None and ln >= 2.2:
        _door(mesh, a, t, n, ln / 2, zfloor, 0 if shutter is not None else 1)
    if ln >= 5.0 and ze - zfloor > 2.5:
        # rain gutter downpipe at the wall's end (each corner gets one from one of its walls)
        _box(mesh, "irl_d_metal", (*(a + t * (ln - 0.18)), zfloor - 0.05), t, n, 0.09, 0.12, ze - zfloor + 0.1,
             top=False, bottom=False)


def _gable_window(mesh, mid, out, v, hv, ze, zr, style):
    """One small window centred in a gable triangle, only if it fits under the roof slope."""
    _, _, variant = style
    w, h = 0.85, 1.05
    z = ze + 0.55
    top = z + h + 0.35
    if zr - ze < 2.2 or top >= zr or hv * (zr - top) / (zr - ze) < w / 2 + 0.25:
        return
    a = mid - v * hv
    _panel(mesh, "irl_d_window", a, v, out, hv, z, w, h, PANEL_OFF,
           _atlas_uv(0 if variant == 2 else variant, tex.WINDOW_VARIANTS))
    _sill(mesh, (*(a + v * hv), z - 0.06), v, out, w + 0.14)


def _details(m, outline, zfloor, ze, style, industrial, kind, area, origin, road_dist, roof_z=None):
    """Openings on every wall; the front door goes on the wall nearest a road (else the longest).
    roof_z(points) -> height of the roof over points (3D buildings): each wall then gets windows up
    to its own eave (a stepped building had windows only up to its lowest roof)."""
    if signed_area(outline) < 0:
        outline = outline[::-1]          # counter-clockwise: the outside is to the right of each wall
    k = len(outline)
    walls = [(outline[i], outline[(i + 1) % k]) for i in range(k)]
    lens = np.array([float(np.hypot(*(q - p))) for p, q in walls])
    zes = [ze] * k
    if roof_z is not None:
        for i, (p, q) in enumerate(walls):
            d = (q - p) / max(lens[i], 1e-6)
            inner = np.array([p + (q - p) * f for f in (0.2, 0.5, 0.8)]) + np.array([-d[1], d[0]]) * 0.5
            z = roof_z(inner)
            z = z[np.isfinite(z)]
            if len(z):
                zes[i] = float(z.min()) - 0.15
    front = int(np.argmax(lens))
    if road_dist is not None:
        mids = np.array([(p + q) / 2 for p, q in walls]) + origin
        nrm = np.array([((q - p)[1], -(q - p)[0]) for p, q in walls]) / np.maximum(lens[:, None], 1e-6)
        probe = mids + nrm * 2.0
        dist = np.asarray(road_dist(probe[:, 0], probe[:, 1]), float)
        dist[lens < 3.0] = np.inf
        if np.isfinite(dist).any():
            front = int(np.argmin(dist))
    apartments = not industrial and (ze - zfloor) >= 7.5 and (
        kind in ("apartments", "residential", "dormitory") or (kind == "yes" and area > 180))
    long_sides = set(np.argsort(lens)[-2:].tolist()) if apartments else set()
    for i, (p, q) in enumerate(walls):
        _facade(m, p, q, zfloor, zes[i], style, door_x=lens[i] / 2 if i == front else None,
                balconies=i in long_sides and i != front, industrial=industrial)


PARAPET_W = 0.22     # m


def _parapet(mesh, ring, z0, z1, zfloor):
    """Inner face and coping of the parapet round a flat roof. (Both faces used to stand in one plane, a wall of paper
    whose two sides flickered through each other.)"""
    d = np.roll(ring, -1, axis=0) - ring
    n = np.column_stack([-d[:, 1], d[:, 0]]) / np.maximum(np.hypot(*d.T), 1e-9)[:, None]      # inwards (ring is ccw)
    m = n + np.roll(n, 1, axis=0)
    m /= np.maximum((m * n).sum(axis=1), 0.35)[:, None]
    inner = ring + m * PARAPET_W
    _walls(mesh, "irl_plinth", inner[::-1], z0, z1, zfloor, plinth=False)
    for a, b, c, e in zip(ring, np.roll(ring, -1, axis=0), np.roll(inner, -1, axis=0), inner):
        q = [(*a, z1), (*b, z1), (*c, z1), (*e, z1)]
        _add_facing(mesh, "irl_plinth", q, (0, 0, 1), [(x / 2.5, y / 2.5) for x, y, _ in q])


def _gable_house(mesh, wall, c, u, v, hu, hv, z0, ze, zfloor, ridge=None, roof="irl_roof_tile_0",
                 style=None, chimney=False):
    pitch = math.radians(38 if hv < 6 else 28)
    if ridge is not None and ridge > ze + 0.5:   # measured ridge height from the surface model
        pitch = min(max(math.atan((ridge - ze) / hv), math.radians(12)), math.radians(55))
    zr = ze + hv * math.tan(pitch)
    o = 0.45
    corners = [c - u * hu - v * hv, c + u * hu - v * hv, c + u * hu + v * hv, c - u * hu + v * hv]
    ring = np.array(corners)
    _walls(mesh, wall, ring if signed_area(ring) > 0 else ring[::-1], z0, ze, zfloor)
    # Gable triangles on the two short sides (plain plaster, at most one small window).
    for s in (-1, 1):
        a = c + s * u * hu - v * hv
        b = c + s * u * hu + v * hv
        m = c + s * u * hu
        uv = [(0, (ze - zfloor) / 4.0), (2 * hv / 4.0, (ze - zfloor) / 4.0), (hv / 4.0, (zr - zfloor) / 4.0)]
        _add_facing(mesh, wall, [(a[0], a[1], ze), (b[0], b[1], ze), (m[0], m[1], zr)],
                    (s * u[0], s * u[1], 0), uv)
        if style is not None:
            _gable_window(mesh, m, s * u, v, hv, ze, zr, style)
    # Two roof planes with overhang, wooden soffit, eave and barge boards.
    drop = o * math.tan(pitch)
    slope_len = (hv + o) / math.cos(pitch)
    fb = 0.22
    for s in (-1, 1):
        r0 = c - u * (hu + o)
        r1 = c + u * (hu + o)
        e0 = r0 + s * v * (hv + o)
        e1 = r1 + s * v * (hv + o)
        pts = [(e0[0], e0[1], ze - drop), (e1[0], e1[1], ze - drop), (r1[0], r1[1], zr), (r0[0], r0[1], zr)]
        L = 2 * (hu + o) / 2.0
        uv = [(0, 0), (L, 0), (L, slope_len / 2.0), (0, slope_len / 2.0)]
        want = (s * v[0] * math.sin(pitch), s * v[1] * math.sin(pitch), math.cos(pitch))
        _add_facing(mesh, roof, pts, want, uv)
        _add_facing(mesh, "irl_d_wood", pts, (-want[0], -want[1], -want[2]), uv)
        board = [(0, 0), (1, 0), (1, 0.1), (0, 0.1)]
        p0, p1 = pts[0], pts[1]
        _add_facing(mesh, "irl_d_wood", [p0, p1, (p1[0], p1[1], p1[2] - fb), (p0[0], p0[1], p0[2] - fb)],
                    (s * v[0], s * v[1], 0), board)
        for e, r_, sg in ((pts[0], pts[3], -1), (pts[1], pts[2], 1)):
            _add_facing(mesh, "irl_d_wood", [e, r_, (r_[0], r_[1], r_[2] - fb), (e[0], e[1], e[2] - fb)],
                        (sg * u[0], sg * u[1], 0), board)
    if chimney:
        p = c + u * hu * 0.35 + v * hv * 0.35
        z_roof = zr - 0.35 * hv * math.tan(pitch)
        hgt = zr - z_roof + 1.1
        back = p - v * 0.275
        _box(mesh, "irl_plinth", (back[0], back[1], z_roof - 0.4), u, v, 0.55, 0.55, hgt, bottom=False)
        _panel(mesh, "irl_plinth", back - u * 0.0, u, -v, 0.0, z_roof - 0.4, 0.55, hgt, 0.0,
               [(0, 0), (0.55, 0), (0.55, hgt), (0, hgt)])   # the box leaves its back open
    return zr


def _measured(ring, height, surface):
    """(eave, ridge) above ground from the surface model inside the footprint, or None.

    Samples a 1 m grid kept 0.8 m inside the outline (walls and eaves blur the edge)."""
    from .trees import points_in_polygon
    lo, hi = ring.min(axis=0), ring.max(axis=0)
    step = max(1.0, float(np.sqrt((hi - lo).prod() / 500)))
    gx, gy = np.meshgrid(np.arange(lo[0] + 0.5, hi[0], step), np.arange(lo[1] + 0.5, hi[1], step))
    p = np.column_stack([gx.ravel(), gy.ravel()])
    p = p[points_in_polygon(p, ring)]
    if len(p) < 4:
        return None
    a, b = ring, np.roll(ring, -1, axis=0)
    ab = b - a
    t = np.clip(((p[:, None, :] - a[None]) * ab[None]).sum(-1) / np.maximum((ab ** 2).sum(-1), 1e-9)[None], 0, 1)
    edge = np.linalg.norm(p[:, None, :] - (a[None] + t[..., None] * ab[None]), axis=2).min(axis=1)
    p = p[edge > 0.8] if (edge > 0.8).sum() >= 4 else p
    zs = surface(p[:, 0], p[:, 1])
    # Roofs are smooth, tree crowns are rough: drop points whose surface bends sharply (trees over
    # or next to the house), and give up if too few roof points are left.
    rough = np.maximum(np.abs(surface(p[:, 0] - 0.5, p[:, 1]) + surface(p[:, 0] + 0.5, p[:, 1]) - 2 * zs),
                       np.abs(surface(p[:, 0], p[:, 1] - 0.5) + surface(p[:, 0], p[:, 1] + 0.5) - 2 * zs))
    smooth = rough < 0.25
    if smooth.sum() < max(4, 0.35 * len(p)):
        return None
    h = (zs - height(p[:, 0], p[:, 1]))[smooth]
    h = h[np.isfinite(h)]
    if len(h) < 4 or np.percentile(h, 90) < 1.8:
        return None   # demolished, under trees only, or not in the data yet
    return float(np.percentile(h, 20)), float(np.percentile(h, 97))


# -- real 3D buildings (swissBUILDINGS3D) ---------------------------------------------------------
B3D_PLAIN = {"Mauer gross": "irl_concrete", "Mauer gross gedeckt": "irl_concrete", "Lagertank": "irl_concrete",
             "Hochkamin": "irl_plinth", "Turm": "irl_plinth", "Sakrales Gebaeude": "irl_plinth",
             "Kapelle": "irl_plinth", "Treibhaus": "irl_wall_ind", "Offenes Gebaeude": "irl_d_wood",
             "Flugdach": "irl_d_wood", "Bruecke gedeckt": "irl_d_wood"}   # wall material, no openings


def _newell(p):
    n = np.zeros(3)
    q = np.roll(p, -1, axis=0)
    n[0] = np.sum((p[:, 1] - q[:, 1]) * (p[:, 2] + q[:, 2]))
    n[1] = np.sum((p[:, 2] - q[:, 2]) * (p[:, 0] + q[:, 0]))
    n[2] = np.sum((p[:, 0] - q[:, 0]) * (p[:, 1] + q[:, 1]))
    ln = np.linalg.norm(n)
    return n / ln if ln > 1e-9 else None


def _planar(mesh, mat, p, n, uv2, back=None):
    """A planar polygon p (k, 3) with normal n: triangulated in its own 2D coordinates uv2 (k, 2),
    every triangle wound to face n. back: material of a reversed copy (roof soffits)."""
    ring = np.asarray(uv2, float)
    flip = signed_area(ring) < 0
    order = np.arange(len(p))[::-1] if flip else np.arange(len(p))
    for i0, i1, i2 in triangulate(ring[order]):
        tri = [order[i0], order[i1], order[i2]]
        pts = [tuple(p[i]) for i in tri]
        uvs = [tuple(uv2[i] / 4.0) for i in tri]
        if np.dot(face_normal(*pts), n) < 0:
            pts, uvs = pts[::-1], uvs[::-1]
        mesh.add_tri(mat, pts, tuple(n), uvs)
        if back is not None:
            mesh.add_tri(back, pts[::-1], tuple(-np.asarray(n)), uvs[::-1])


GLASS_H = 55.0     # m: office towers this tall are glass curtain walls (Prime Tower, Mobimo Tower ...)


def _glassy(tags, b3, zfloor):
    """Glass facade: tagged so in OSM, or a high-rise of the survey."""
    mats = {str(tags.get(k, "")).lower() for k in ("building:material", "building:facade:material", "facade:material")}
    if "glass" in mats:
        return True
    tops = [float(np.max(np.asarray(r)[:, 2])) for r in b3.roofs if len(r)]
    return bool(tops) and max(tops) - zfloor > GLASS_H


def _attached_roofs(roofs, walls, snap=0.25):
    """Roof polygons that are part of the building: connected (shared corners, chained over other roof
    pieces) to a wall. Loose roof slabs of the survey floated over the house, seen only from above."""
    if not walls or len(roofs) < 2:
        return roofs
    on = _joined(roofs, walls, snap)
    if not any(on):        # (a roof-only object such as a canopy: keep it whole)
        return roofs
    # (a piece whose corners only do not meet the others' is part of the roof: 149 houses of a test town had holes)
    return closed.roofs(roofs, on)


def _joined(roofs, walls, snap=0.25):
    """Per roof piece: does it meet a wall, or another piece that does?"""
    key = lambda p: (int(round(p[0] / snap)), int(round(p[1] / snap)), int(round(p[2] / snap)))   # noqa: E731
    wall_keys = {key(p) for w in walls for p in w}
    keys = [{key(p) for p in r} for r in roofs]
    on = [bool(k & wall_keys) for k in keys]
    changed = True
    while changed:
        changed = False
        for i, k in enumerate(keys):
            if not on[i] and any(on[j] and k & keys[j] for j in range(len(keys))):
                on[i] = changed = True
    return on


APART = 1.5        # m from every wall: a roof piece out there does not belong on the house's walls


def _apart(roofs, walls):
    """Splits off the roof pieces standing free beside the house (platform roofs and porches filed under it):
    (pieces of the house, free pieces). They hung in the air as thin plates."""
    if not walls or len(roofs) < 2:
        return roofs, []
    on = _joined(roofs, walls)
    if not any(on):
        return roofs, []
    W = np.concatenate([w[:, :2] for w in walls])
    mine, free = [], []
    for r, j in zip(roofs, on):
        far = not j and np.median(np.hypot(W[:, None, 0] - r[None, :, 0], W[:, None, 1] - r[None, :, 1]).min(axis=0)) > APART
        if far:                # (a dormer or a flat top in the middle of a big roof is far from the walls too)
            T = closed.tris([q for q, k in zip(roofs, on) if k])
            c = np.vstack([r[:, :2].mean(axis=0), r[:, :2] * 0.9 + r[:, :2].mean(axis=0) * 0.1])
            far = np.isfinite(closed._over(T, c)).any(axis=1).mean() < 0.3 if len(T) else True
        (free if far else mine).append(r)
    return mine, free


def _not_cellars(b3, cellars):
    """The surveyed building without its free roof pieces over an underground building (a car park's lid, on
    which there is ground): they hovered over the street beside it."""
    walls, roofs = [np.asarray(w) for w in b3.walls if len(w) >= 3], [np.asarray(r) for r in b3.roofs if len(r) >= 3]
    _, free = _apart(roofs, walls)
    if not free:
        return b3
    from .trees import points_in_polygon
    gone = [id(r) for r in free if any(points_in_polygon(
        np.vstack([r[:, :2].mean(axis=0), r[:, :2] * 0.8 + r[:, :2].mean(axis=0) * 0.2]), c).mean() > 0.6 for c in cellars)]
    if not gone:
        return b3
    import copy
    b3 = copy.copy(b3)
    b3.roofs = [r for r in roofs if id(r) not in gone]
    return b3


def _from_3d(mesh, b, off, zfloor, wall, roof, kind3d, ground=None):
    """Walls and roofs of a swissBUILDINGS3D building, moved by -off (chunk origin, push).
    Returns (eave = lowest roof edge, top)."""
    plain = B3D_PLAIN.get(kind3d)
    wall = plain or wall
    roofs = [r - off for r in b.roofs if len(r) >= 3]
    walls = [w - off for w in b.walls if len(w) >= 3]
    up = np.array([0.0, 0.0, 1.0])
    foot = closed.feet(walls)        # lowest wall point per corner (5 cm)
    for w in walls:
        n = _newell(w)
        if n is None:
            continue
        if abs(n[2]) > 0.7:          # (a near-horizontal "wall": treat as roof)
            roofs.append(w)
            continue
        h = np.cross(up, n)
        h /= max(np.linalg.norm(h), 1e-9)
        w = w.copy()
        # (corner by corner, the same for every triangle that shares it: with the lowest point of each
        # triangle only one of two neighbours went down and a slanted slit opened between them)
        low = np.array([p[2] < foot.get((round(p[0] * 20), round(p[1] * 20)), -np.inf) + 0.05 for p in w])
        w[low, 2] -= 1.0             # into the ground: the terrain under a house is not the model's
        uv2 = np.column_stack([w @ h, w[:, 2] - zfloor])
        _planar(mesh, wall, w, n, uv2)
    roofs, free = _apart(roofs, walls)
    if free:                     # platform roofs beside it: slabs on posts
        _open_roof(mesh, free)
        _canopy_posts(mesh, free, zfloor, ground=ground)
    roofs = _attached_roofs(roofs, walls)
    if walls:                    # closed all round: up to the roof, and a lid where the survey has none
        for q, n in closed.gaps(walls, roofs):
            h = np.array([-n[1], n[0]])
            _planar(mesh, wall, q, np.array([n[0], n[1], 0.0]), np.column_stack([q[:, :2] @ h, q[:, 2] - zfloor]))
        if kind3d not in B3D_PLAIN:
            for q in closed.lids([g - off for g in b.grounds if len(g) >= 3], roofs, walls):
                _planar(mesh, "irl_roof_flat", q, up, q[:, :2], back="irl_plinth")
    eave, top = np.inf, -np.inf
    if not walls:
        _open_roof(mesh, [r for r in roofs if (n := _newell(r)) is not None and abs(n[2]) > 0.2])
    for r in roofs:
        n = _newell(r)
        if n is None:
            continue
        if n[2] < 0:
            n = -n
        if not walls and n[2] > 0.2:      # an open roof is a slab, no sheet of paper
            eave, top = min(eave, float(r[:, 2].min())), max(top, float(r[:, 2].max()))
            continue
        eave, top = min(eave, float(r[:, 2].min())), max(top, float(r[:, 2].max()))
        if n[2] > 0.97:              # flat roof (its underside too: an overhang seen from below)
            _planar(mesh, "irl_roof_flat", r, n, r[:, :2], back="irl_plinth")
            continue
        e = np.cross(up, n)          # along the eave
        e /= max(np.linalg.norm(e), 1e-9)
        s = np.cross(n, e)           # up the slope, in the roof plane
        mat = "irl_plinth" if kind3d in ("Mauer gross", "Mauer gross gedeckt") else roof
        _planar(mesh, mat, r, n, np.column_stack([r @ e, r @ s]) * 2.0,
                back="irl_d_wood")
    if not np.isfinite(eave):
        zs = np.concatenate([w[:, 2] for w in walls]) if walls else np.array([zfloor + 3.0])
        eave = top = float(zs.max())
    elif not walls:
        _canopy_posts(mesh, roofs, zfloor, ground=ground)
    return eave, top, walls


def _open_roof(mesh, roofs):
    """Roof pieces as a slab: top, underside and edge."""
    _fascia(mesh, roofs)
    for r in roofs:
        n = _newell(r)
        if n is None or abs(n[2]) <= 0.2:
            continue
        n = -n if n[2] < 0 else n
        _planar(mesh, "irl_roof_flat", r, n, r[:, :2])
        _planar(mesh, "irl_plinth", r - [0, 0, SLAB], -n, r[:, :2])


SLAB = 0.35          # m: thickness of an open roof (canopy, platform or bus-stop roof)


def _fascia(mesh, roofs):
    """The edge of an open roof all round, SLAB high: outline edges are those only one roof polygon has."""
    seen = {}
    for r in roofs:
        for a, b in zip(r, np.roll(r, -1, axis=0)):
            k = tuple(sorted((tuple(np.round(a * 20).astype(int)), tuple(np.round(b * 20).astype(int)))))
            seen.setdefault(k, []).append((a, b))
    down = np.array([0.0, 0.0, SLAB])
    for v in seen.values():
        a, b = v[0]
        d = b[:2] - a[:2]
        ln = float(np.hypot(*d))
        if len(v) > 1 or ln < 0.05:
            continue
        n = np.array([d[1], -d[0], 0.0]) / ln
        quad = np.array([a - down, b - down, b, a])
        uv = np.array([(0, 0), (ln, 0), (ln, SLAB), (0, SLAB)])
        for sg in (1.0, -1.0):          # (both ways: the outline may run either way round)
            _planar(mesh, "irl_plinth", quad, n * sg, uv)


def open_roof(a) -> bool:
    """A roof on posts (canopy, bus station, platform roof, carport): the ground under it is open."""
    b = getattr(a, "b3d", None)
    if b is not None:
        return not b.walls
    return a.tags.get("building") in ("roof", "carport")


POST_EVERY = 8.0     # m between the posts of a roof-only structure (canopy, platform roof)


def _near_fuel(a, fuel, reach=40.0):
    if not fuel or not a.outers:
        return False
    c = np.asarray(a.outers[0], float).mean(axis=0)
    return any(np.linalg.norm(c - f) < reach for f in fuel)


def _clusters(roofs, snap=0.3):
    """Roof pieces grouped by common corners (one roof each)."""
    keys = [{tuple(np.round(p / snap).astype(int)) for p in r} for r in roofs]
    out = []
    for r, k in zip(roofs, keys):
        hit = [g for g in out if g[1] & k]
        out = [g for g in out if not g[1] & k]
        out.append(([q for g in hit for q in g[0]] + [r], k.union(*[g[1] for g in hit])))
    return [g[0] for g in out]


POST_MAX = 14.0      # m: no post is taller


def _canopy_posts(mesh, roofs, zfloor, inset=0.6, size=0.24, ground=None):
    """Posts under a roof-only 3D object (station canopy, Flugdach): along its outline, inset a little,
    from the ground to the roof's underside there. ground(x, y): the ground at each post (one height for the
    whole roof left roofs on a slope hanging)."""
    lone = _clusters(roofs)
    if len(lone) > 1:
        for q in lone:
            _canopy_posts(mesh, q, zfloor, inset, size, ground)
        return
    pts = np.concatenate([r for r in roofs])
    if len(pts) < 3:
        return
    xy = pts[:, :2]
    c = xy.mean(axis=0)
    ang = np.arctan2(*(xy - c).T[::-1])
    ring = xy[np.argsort(ang)]
    from .roads import resample
    ring = np.vstack([ring, ring[:1]])
    if len(ring) < 3:
        return
    line = resample(ring, POST_EVERY)
    for p in line[:-1]:
        d = c - p
        L = np.linalg.norm(d)
        if L < inset * 2:
            continue
        q = p + d / L * inset
        near = pts[np.argsort(np.linalg.norm(xy - q, axis=1))[:3]]
        z1 = float(near[:, 2].min()) - 0.05
        z0 = zfloor if ground is None else float(ground(q[:1], q[1:2])[0])
        if not 2.0 <= z1 - z0 <= POST_MAX:      # (nor beyond the edge of the map, where the ground is nan)
            continue
        h = size / 2
        for (ax, ay), (bx, by), n in (((-h, -h), (h, -h), (0, -1)), ((h, -h), (h, h), (1, 0)),
                                       ((h, h), (-h, h), (0, 1)), ((-h, h), (-h, -h), (-1, 0))):
            quad = np.array([(q[0] + ax, q[1] + ay, z0 - 0.5), (q[0] + bx, q[1] + by, z0 - 0.5),
                             (q[0] + bx, q[1] + by, z1), (q[0] + ax, q[1] + ay, z1)])
            _planar(mesh, "irl_plinth", quad, np.array([n[0], n[1], 0.0]),
                    np.column_stack([quad[:, 0] + quad[:, 1], quad[:, 2]]) * 0.5)


def _vertical_span(w, h, u):
    """z interval where wall polygon w (k, 3) crosses the vertical line at u along h (None if not)."""
    uu = w[:, :2] @ h
    zs = []
    k = len(w)
    for i in range(k):
        u0, u1 = uu[i], uu[(i + 1) % k]
        z0, z1 = w[i, 2], w[(i + 1) % k, 2]
        if (u0 - u) * (u1 - u) <= 0 and abs(u1 - u0) > 1e-9:
            zs.append(z0 + (z1 - z0) * (u - u0) / (u1 - u0))
        elif abs(u0 - u) < 1e-9:
            zs.append(z0)
    return (min(zs), max(zs)) if zs else None


WALL_BIN = 0.5      # facade coverage is checked every WALL_BIN m along a wall
WALL_JOIN = 0.3     # m: height intervals of wall pieces this close count as one continuous wall


def _covered_from_ground(spans):
    """Per bin [(z0, z1), ...] -> (bottom, top) of the continuous wall from the lowest piece up: pieces
    overlapping or within WALL_JOIN of each other join; a gap ends it (arcades, open ground floors).
    Empty bins: (inf, -inf)."""
    nb = len(spans)
    bot, top = np.full(nb, np.inf), np.full(nb, -np.inf)
    for k, sp in enumerate(spans):
        if not sp:
            continue
        sp = sorted(sp)
        b, t = sp[0]
        for z0, z1 in sp[1:]:
            if z0 > t + WALL_JOIN:
                break
            t = max(t, z1)
        bot[k], top[k] = b, t
    return bot, top


def _wall_lines(walls):
    """Facade lines of a 3D building from its wall polygons: [(a, b, z_bottom, z_eave)] with the
    outside to the RIGHT of a -> b (as _facade expects). The survey delivers facades as triangles
    and split pieces: all pieces of one wall plane (direction within 4 deg, offset within 0.15 m,
    chained) that overlap or touch along it are merged. Each merged wall is cut where its pieces do
    not cover it from the ground up or where its height jumps (a low annex beside a high house, an
    open carport): openings only where there is wall (round 17: a window in a wall that was not
    there). The eave is the lower of the wall's heights at its two ends (gables do not count). Lines
    lying on top of each other (a wall surveyed twice, 0.2 m apart) are kept once (flickering windows).
    The model's ground polygon is no outline of the walls (median 2.5 m off): openings go on the walls."""
    items = []
    for w in walls:
        n = _newell(w)
        if n is None or abs(n[2]) > 0.3:
            continue
        nh = n[:2] / max(np.linalg.norm(n[:2]), 1e-9)
        items.append((math.atan2(nh[1], nh[0]), float(w[:, :2].mean(axis=0) @ nh), w, nh))
    items.sort(key=lambda it: (it[0], it[1]))
    groups = []                                     # [angle, offset, [(w, nh)]]
    for ang, off, w, nh in items:
        for g in groups:
            da = abs((ang - g[0] + math.pi) % (2 * math.pi) - math.pi)
            if da < math.radians(4.0) and abs(off - g[1]) < 0.15:
                g[2].append((w, nh))
                g[1] = off if off > g[1] else g[1]
                break
        else:
            groups.append([ang, off, [(w, nh)]])
    out = []
    for _, _, group in groups:
        nh = group[0][1]
        h = np.array([-nh[1], nh[0]])           # along the wall; outside (nh) is to the right of +h
        items_ = sorted(((float((w[:, :2] @ h).min()), float((w[:, :2] @ h).max()), w) for w, _ in group),
                        key=lambda it: it[0])
        clusters, cur = [], None
        for lo, hi, w in items_:
            if cur is not None and lo <= cur[1] + 0.3:
                cur[1] = max(cur[1], hi)
                cur[2].append(w)
            else:
                cur = [lo, hi, [w]]
                clusters.append(cur)
        for lo, hi, ws in clusters:
            if hi - lo < 1.0:
                continue
            across = np.array([float(w[:, :2].mean(axis=0) @ nh) for w in ws])
            if across.max() - across.min() > PLANE_SPREAD:
                continue      # an uneven facade (bays, steps): openings would sink in or float
            o = float(across.max())                 # on the outermost piece, never inside the wall
            zmin = float(min(w[:, 2].min() for w in ws))
            # coverage along the wall: per bin the wall pieces' height intervals; the wall reaches as high
            # as they cover it CONTINUOUSLY from the ground up (round B: a 1 m plinth step and a parapet on
            # the same plane, nothing between them = an arcade, made one "wall" from the ground to the roof
            # and its windows floated over the pavement, Basel Bankverein)
            nb = max(int(np.ceil((hi - lo) / WALL_BIN)), 1)
            uc = lo + (np.arange(nb) + 0.5) * (hi - lo) / nb
            spans = [[] for _ in range(nb)]
            for w in ws:
                uu = w[:, :2] @ h
                for k in np.flatnonzero((uc >= uu.min() - 1e-6) & (uc <= uu.max() + 1e-6)):
                    sp = _vertical_span(w, h, uc[k])
                    if sp is not None:
                        spans[k].append(sp)
            bot, top = _covered_from_ground(spans)
            ok = (bot < zmin + 0.6) & (top > zmin + 2.4)
            k = 0
            while k < nb:
                if not ok[k]:
                    k += 1
                    continue
                j = k + 1
                while j < nb and ok[j] and abs(top[j] - top[j - 1]) < 1.2:
                    j += 1
                u0, u1 = lo + k * (hi - lo) / nb, lo + j * (hi - lo) / nb
                if u1 - u0 >= 1.0:
                    ze = float(min(top[k:min(k + 2, j)].min(), top[max(j - 2, k):j].min()))
                    out.append((h * u0 + nh * o, h * u1 + nh * o, zmin, ze))
                k = j
    return _dedupe_lines(out)


def _dedupe_lines(lines, gap=0.6):
    """Drop facade lines that lie over a longer one (parallel, within gap across, mostly overlapping)."""
    keep = []
    order = sorted(range(len(lines)), key=lambda i: -float(np.hypot(*(lines[i][1] - lines[i][0]))))
    for i in order:
        a, b, _, _ = lines[i]
        d = (b - a) / max(float(np.hypot(*(b - a))), 1e-9)
        dup = False
        for j in keep:
            c, e, _, _ = lines[j]
            f = (e - c) / max(float(np.hypot(*(e - c))), 1e-9)
            if float(d @ f) < 0.99:
                continue
            nrm = np.array([f[1], -f[0]])
            if abs(float((a - c) @ nrm)) > gap:
                continue
            s0, s1 = sorted((float((a - c) @ f), float((b - c) @ f)))
            L = float(np.hypot(*(e - c)))
            ov = min(s1, L) - max(s0, 0.0)
            if ov > 0.5 * (s1 - s0):
                dup = True
                break
        if not dup:
            keep.append(i)
    return [lines[i] for i in sorted(keep)]


def _details_3d(m, lines, zfloor, style, industrial, kind, area, origin, road_dist):
    """_details on the facade lines of a 3D building (see _wall_lines)."""
    if not lines:
        return
    lens = np.array([float(np.hypot(*(b - a))) for a, b, _, _ in lines])
    front = int(np.argmax(lens))
    ground = [zb < zfloor + 1.5 for _, _, zb, _ in lines]
    if road_dist is not None:
        mids = np.array([(a + b) / 2 for a, b, _, _ in lines]) + origin
        nrm = np.array([((b - a)[1], -(b - a)[0]) for a, b, _, _ in lines]) / np.maximum(lens[:, None], 1e-6)
        probe = mids + nrm * 2.0
        dist = np.asarray(road_dist(probe[:, 0], probe[:, 1]), float)
        dist[(lens < 3.0) | ~np.array(ground)] = np.inf
        if np.isfinite(dist).any():
            front = int(np.argmin(dist))
    for i, (a, b, zb, ze) in enumerate(lines):
        zf = zfloor if ground[i] else zb + 0.2       # (an upper part's wall starts on a lower roof)
        if ze - zf < 2.4:
            continue
        apartments = not industrial and (ze - zf) >= 7.5 and (
            kind in ("apartments", "residential", "dormitory") or (kind == "yes" and area > 180))
        _facade(m, a, b, zf, ze - 0.15, style, door_x=lens[i] / 2 if i == front and ground[i] else None,
                balconies=apartments and lens[i] > 8 and i != front, industrial=industrial)


def _simplify_ring(ring, eps=0.3):
    """Closed ring without the many short, nearly collinear pieces of a surveyed outline (a long
    facade came as a dozen 1-2 m walls, each too short for a window). Douglas-Peucker on the ring,
    split at its two farthest points."""
    ring = np.asarray(ring, float)
    if len(ring) <= 4:
        return ring

    def dp(p):
        if len(p) <= 2:
            return p
        a, b = p[0], p[-1]
        d = b - a
        ln = np.hypot(*d)
        if ln < 1e-9:
            dist = np.linalg.norm(p - a, axis=1)
        else:
            dist = np.abs(d[0] * (p[:, 1] - a[1]) - d[1] * (p[:, 0] - a[0])) / ln
        k = int(np.argmax(dist))
        if dist[k] <= eps:
            return np.array([a, b])
        return np.vstack([dp(p[:k + 1])[:-1], dp(p[k:])])
    i = 0
    j = int(np.argmax(np.linalg.norm(ring - ring[0], axis=1)))
    closed = np.vstack([ring, ring[:1]])
    first = dp(closed[i:j + 1])
    second = dp(closed[j:])
    out = np.vstack([first[:-1], second[:-1]])
    return out if len(out) >= 3 and abs(signed_area(out)) > 0.5 * abs(signed_area(ring)) else ring


def _roof_heights(roofs):
    """roof_z(points (n, 2)) for _details: the highest roof plane over each point, NaN if none."""
    from .trees import points_in_polygon
    planes = []
    for r in roofs:
        n = _newell(r)
        if n is None or abs(n[2]) < 0.05:
            continue
        planes.append((r[:, :2], r[0], n, r[:, :2].min(axis=0), r[:, :2].max(axis=0)))

    def roof_z(pts):
        z = np.full(len(pts), np.nan)
        for ring, p0, n, lo, hi in planes:
            m = np.all((pts >= lo) & (pts <= hi), axis=1)
            if not m.any():
                continue
            idx = np.where(m)[0]
            inside = points_in_polygon(pts[idx], ring)
            if not inside.any():
                continue
            q = pts[idx[inside]]
            zz = p0[2] - (n[0] * (q[:, 0] - p0[0]) + n[1] * (q[:, 1] - p0[1])) / n[2]
            z[idx[inside]] = np.fmax(z[idx[inside]], zz)
        return z
    return roof_z


NUDGE_MAX = 2.0      # m: a surveyed house reaching at most this far into a carriageway is nudged out of it
NUDGE_CLEAR = 0.35   # m beyond the carriageway edge (hw + flare) where nudged vertices end up


def _nudged(b3, roads, index, shift):
    """swissBUILDINGS3D building with its wall and roof vertices that stand inside a drawn carriageway moved
    out to its edge + NUDGE_CLEAR, or b3 itself. The final wall rule (validate.walls_in_roads) cuts a band
    0.1-4 m above the road out of such a facade and the upper floors floated over the lane with a hole into
    the house under them (Basel, road 220 and the old-town lanes, round B). Only when every intruding vertex
    is at most NUDGE_MAX deep (a deeper house is the road's problem: fit_surveyed / the cut) and only for
    roads at the house's level (not tunnels: a passage under a house stays one, see tunnels.clear_buildings).
    A vertex's new place depends on its old xy only, so vertical walls stay vertical."""
    import copy
    polys = [np.asarray(p, float) for p in b3.walls + b3.roofs]
    if not polys or roads is None or index is None:
        return b3
    V = np.concatenate([p[:, :2] for p in polys]) + shift
    lo, hi = V.min(axis=0) - NUDGE_MAX - 8.0, V.max(axis=0) + NUDGE_MAX + 8.0
    pairs = index.near(lo[0], lo[1], hi[0], hi[1])
    if not pairs:
        return b3
    zlo, zhi = b3.base, b3.top
    new = V.copy()
    moved = False
    by_road = {}
    for ri, si in pairs:
        by_road.setdefault(ri, []).append(si)
    for _ in range(2):                            # (two passes: a corner between two lanes)
        for ri, sis in by_road.items():
            r = roads[ri]
            if r.z is None or r.tunnel or r.bridge:
                continue
            shown = roads_mod.driven(r)
            n = len(r.pts)
            sis = np.array([si for si in sis if si + 1 < n and shown[si] and shown[si + 1]], int)
            if not len(sis):
                continue
            zr = float(r.z[sis].min())
            if not (zlo < zr + 4.0 and zhi > zr + 0.1):
                continue
            fl = r.flare if r.flare is not None and len(r.flare) == n else np.zeros(n)
            a, bb = r.pts[sis], r.pts[sis + 1]
            t, dist, _ = roads_mod._project_many(new, a, bb)
            k = np.argmin(dist, axis=1)               # the nearest drawn segment of this road
            j = np.arange(len(new))
            t, dist, si = t[j, k], dist[j, k], sis[k]
            edge = r.hw + fl[si] * (1 - t) + fl[si + 1] * t
            first = (si == 0) | ~shown[np.maximum(si - 1, 0)]
            last = (si + 2 >= n) | ~shown[np.minimum(si + 2, n - 1)]
            inside = (dist < edge) & ~((t <= 0.0) & first) & ~((t >= 1.0) & last)   # (no cap past a ribbon's end)
            if not inside.any():
                continue
            if (edge[inside] - dist[inside] > NUDGE_MAX).any() or (dist[inside] < 0.05).any():
                return b3                         # (too deep, or on the centre line: no direction)
            q = r.pts[si[inside]] + t[inside, None] * (r.pts[si[inside] + 1] - r.pts[si[inside]])
            dirn = (new[inside] - q) / dist[inside, None]
            new[inside] = q + dirn * (edge[inside] + NUDGE_CLEAR)[:, None]
            moved = True
    if not moved:
        return b3
    out = copy.copy(b3)
    k = 0
    walls, roofs = [], []
    for i, p in enumerate(polys):
        p = p.copy()
        p[:, :2] = new[k:k + len(p)] - shift
        k += len(p)
        (walls if i < len(b3.walls) else roofs).append(p)
    out.walls, out.roofs = walls, roofs
    return out


def _build_job(shared, areas):
    """One group of buildings (runs in a worker process): (chunks, footprints, measured)."""
    dem, dsm, region, roads, index = shared
    stats = {}
    chunks, footprints = build(areas, dem.sample, region, log=lambda m: None, surface=dsm.sample,
                               road_dist=lambda x, y: roads_mod.edge_distance(roads, index, x, y), stats=stats,
                               roads=roads, index=index)
    return chunks, footprints, stats.get("measured", 0)


def build_all(areas, dem, dsm, region, roads, index, chunk=TILE, log=print):
    """build() on all cores: the buildings are split into spatially compact groups (whole chunks),
    the chunk meshes of all groups are merged afterwards."""
    keyed = []
    for a in areas:
        if a.tags.get("building") and a.outers:
            c = np.asarray(a.outers[0], float).mean(axis=0)
            keyed.append(((int(c[0] // chunk), int(c[1] // chunk)), a))
    keyed.sort(key=lambda ka: ka[0])
    n_jobs = max(1, min(len(keyed) // 20, 4 * parallel.WORKERS))
    cellars = [np.asarray(a.outers[0], float) for a in areas if a.tags.get("building") and a.outers
               and (a.tags.get("location") == "underground" or str(a.tags.get("layer", "0")).startswith("-"))]
    if cellars:
        for _, a in keyed:
            if getattr(a, "b3d", None) is not None:
                a.b3d = _not_cellars(a.b3d, cellars)
    groups, cur, size = [], [], max(1, len(keyed) // n_jobs)
    for k, (key, a) in enumerate(keyed):
        if len(cur) >= size and key != keyed[k - 1][0]:
            groups.append(cur)
            cur = []
        cur.append(a)
    if cur:
        groups.append(cur)
    chunks, footprints, measured = {}, [], 0
    for ch, fp, ms in parallel.pmap_shared(_build_job, (dem, dsm, region, roads, index), groups):
        for key, (m, off) in ch.items():
            if key in chunks:
                chunks[key][0].extend(m)
            else:
                chunks[key] = (m, off)
        footprints += fp
        measured += ms
    log(f"Buildings: {len(footprints)} in {len(chunks)} tiles, {measured} with measured heights")
    from . import tunnels as tunnels_mod
    tunnels_mod.clear_buildings(chunks, roads, log)      # (a passage under a house stays open)
    return chunks, footprints


def build(areas, height, region, chunk=TILE, log=print, surface=None, road_dist=None, stats=None, roads=None,
          index=None):
    """Return {chunk key: (Mesh with chunk-local x/y, (ox, oy))} and the footprints.

    height(x, y) gives the ground height (arrays); surface(x, y), if given, the swissSURFACE3D
    surface model, from which real eave and ridge heights are measured; road_dist(x, y), if given,
    the distance to the nearest road, so the front door faces the street. roads + index (SegmentIndex): surveyed
    houses reaching a little into a carriageway are nudged out of it (_nudged)."""
    chunks: dict[tuple, Mesh] = {}
    footprints = []
    count = measured = 0
    fuel = [np.asarray(f.outers[0], float).mean(axis=0) for f in areas
            if f.tags.get("amenity") == "fuel" and f.outers]          # (their canopy comes from barriers.py)
    for a in areas:
        kind = a.tags.get("building")
        if a.tags.get("parking") == "multi-storey" or a.tags.get("amenity") == "parking" and kind not in (None, "no"):
            kind = "parking"          # multi-storey car park: open decks, no windows
        if kind == "roof" and getattr(a, "b3d", None) is not None and not _near_fuel(a, fuel):
            pass               # a surveyed canopy (Bern station Baldachin, platform roofs): built with posts
        elif not kind or kind in SKIP or a.tags.get("location") == "underground":
            continue
        if _num(a.tags.get("layer")) is not None and str(a.tags.get("layer", "0")).startswith("-"):
            continue
        ring = clean_ring(a.outers[0]) if a.outers else None
        if ring is None or len(ring) < 3:
            continue
        area = abs(signed_area(ring))
        if area < 6:
            continue
        cx, cy = ring.mean(axis=0)
        if not region.contains(cx, cy):
            continue
        zs = height(ring[:, 0], ring[:, 1])
        zfloor = float(np.median(zs))
        z0 = float(zs.min()) - 1.0
        b3 = getattr(a, "b3d", None)
        if b3 is not None:
            # The real building: walls and roof as surveyed (no more flat boxes up to the ridge,
            # no 20 m stone plinths on slopes), our openings on its walls.
            key = (int(cx // chunk), int(cy // chunk))
            m = chunks.setdefault(key, Mesh())
            ox, oy = (key[0] + 0.5) * chunk, (key[1] + 0.5) * chunk
            shift = np.asarray(a.outers[0][0], float) - np.asarray(a.orig[0], float)   # (push_buildings)
            b3 = _nudged(b3, roads, index, shift)
            kind3d = a.tags.get("b3d:kind", "")
            industrial = kind in METAL
            style = None if industrial else tex.FACADES[_variant(a.id, "wall", len(tex.FACADES))]
            wall = _wall_material(kind, a.id)
            glass = _glassy(a.tags, b3, zfloor)
            if glass:
                wall = "irl_wall_glass"
            roof = f"irl_roof_tile_{_variant(abs(a.id) + zlib.crc32(b3.egid.encode()), 'roof', len(tex.ROOFS))}"
            ze, top, walls3 = _from_3d(m, b3, np.array([ox - shift[0], oy - shift[1], 0.0]), zfloor, wall, roof, kind3d,
                                       ground=lambda x, y: height(x + ox, y + oy))
            if not glass and kind not in ("parking", "roof") and kind3d not in B3D_PLAIN and kind not in SMALL and area >= 25 \
                    and top - zfloor >= 2.6:
                _details_3d(m, _wall_lines(walls3), zfloor, style, industrial, kind, area, np.array([ox, oy]),
                            road_dist)
            footprints.append((ring, zfloor, top))
            count += 1
            continue
        eave, pitched = _heights(a.tags, kind, area)
        ridge = None
        bunker = _bunker(a.tags)
        if bunker:
            eave, pitched = min(BUNKER_H, eave), False
        elif surface is not None:
            m_ = _measured(ring, height, surface)
            if m_ is not None:
                e_low, top_ = m_
                measured += 1
                if pitched and top_ - e_low > 1.2:
                    eave, ridge = max(2.4, e_low), zfloor + top_
                else:
                    eave = max(2.4, top_ if not pitched else e_low)
        if "irl:max_height" in a.tags:            # (under a bridge: buildings3d._under_deck)
            eave, pitched, ridge = min(eave, float(a.tags["irl:max_height"]) - 0.45), False, None
        ze = zfloor + eave
        wall = "irl_concrete" if bunker else _wall_material(kind, a.id)

        key = (int(cx // chunk), int(cy // chunk))
        m = chunks.setdefault(key, Mesh())
        ox, oy = (key[0] + 0.5) * chunk, (key[1] + 0.5) * chunk
        local = ring - np.array([ox, oy])

        industrial = kind in METAL
        style = None if industrial else tex.FACADES[_variant(a.id, "wall", len(tex.FACADES))]
        small = kind in SMALL or area < 25 or bunker
        roof = f"irl_roof_tile_{_variant(a.id, 'roof', len(tex.ROOFS))}"
        c, (u, v), (hu, hv) = min_area_rect(local)
        rect_fit = area / max(4 * hu * hv, 1e-6)
        if pitched and rect_fit > 0.82 and hv > 1.5:
            top = _gable_house(m, wall, c, u, v, hu, hv, z0, ze, zfloor, ridge, roof=roof,
                               style=None if small else style,
                               chimney=not small and _variant(a.id, "chimney", 3) == 0)
            outline = np.array([c - u * hu - v * hv, c + u * hu - v * hv, c + u * hu + v * hv,
                                c - u * hu + v * hv])
        else:
            parapet = 0.0 if small else 0.45
            _walls(m, wall, local, z0, ze + parapet, zfloor, plinth=not bunker)
            if parapet:   # inner face of the parapet
                _parapet(m, local, ze, ze + parapet, zfloor)
            for i0, i1, i2 in triangulate(local):
                p = [(local[i][0], local[i][1], ze) for i in (i0, i1, i2)]
                uv = [(local[i][0] / 4, local[i][1] / 4) for i in (i0, i1, i2)]
                m.add_tri("irl_concrete" if bunker else "irl_roof_flat", p, (0, 0, 1), uv)
            top = ze + parapet
            outline = local
        if not small and kind != "parking":
            _details(m, outline, zfloor, ze, style, industrial, kind, area, np.array([ox, oy]), road_dist)
        footprints.append((ring, zfloor, top))
        count += 1
    if stats is not None:
        stats["measured"] = measured
    log(f"Buildings: {count} in {len(chunks)} tiles, {measured} with measured heights")
    return {k: (m, ((k[0] + 0.5) * chunk, (k[1] + 0.5) * chunk)) for k, m in chunks.items()}, footprints
