"""Road tunnels: a concrete tube along the tunnel way, portal walls where it enters the hill, lamps
on the ceiling, and the terrain kept above the tube.

The road inside a tunnel is an ordinary ribbon that floats free of the terrain (Road.tunnel, which
also sets Road.bridge); without a tube the hill above it was seen from below, i.e. not at all (one-
sided terrain): the driver looked into the sky. one town lost its main road through a hill."""

from __future__ import annotations

import math

import numpy as np

from ..mesh import Mesh
from . import roads as roads_mod

WALK = 0.9          # narrow service walkway beside the carriageway, inside the tube
WALL_H = 3.9        # vertical wall height above the road
CROWN = 5.7         # arch top above the road
ARCH = 7            # segments of the arch
PORTAL_W = 3.0      # portal wall beyond the tube on each side
LAMP_EVERY = 12.0   # ceiling lamps (m)
COVER = 0.4         # terrain at least this far above the tube's crown
FLANK = 8.0         # m beside the tube where the raised hill falls away
SLOPE = 0.9         # its fall (m per m)
MOUTH = 2.5         # m in front of a portal where the terrain in the tube's lane is cut out
MOUTH_IN = 1.9      # m behind it (the collar on the portal covers that, COLLAR)
COLLAR = 3.4        # m: the concrete collar on top of a portal runs back into the hill this far


def _section(half, crown=CROWN):
    """Tube cross-section (lateral offset, height) from the left foot over the arch to the right foot.
    A lower crown (a street right above, see _headroom) flattens the arch."""
    wall = min(WALL_H, crown - 0.35)      # (a low one is a box: a scaled arch came down to 3.8 m over the lane)
    pts = [(-half, -0.3), (-half, wall)]
    for k in range(1, ARCH):
        a = math.pi * k / ARCH
        pts.append((-half * math.cos(a), wall + (crown - wall) * math.sin(a)))
    pts += [(half, wall), (half, -0.3)]
    return pts


CROWN_MIN = 4.15    # m: lowest crown under a street above (above validate.WALL_HEAD: the vault is no wall)
OVER_GAP = 0.08     # m kept between the tube (or the underpass roof) and the street surface above it


def _headroom(r, left, over):
    """Per point (crown, roof) heights above the road: the tube's crown and an underpass's roof slab stay
    under any carriageway that crosses over it (Bern Eigerplatz: the arch stood 0.7 m out of the street
    above the 5 m deep underpass)."""
    n = len(r.pts)
    half = r.hw + WALK + (r.flare if r.flare is not None and len(r.flare) == n else np.zeros(n))
    q = np.concatenate([r.pts + left * (o * half)[:, None] for o in (-1.0, -0.5, 0.0, 0.5, 1.0)])
    zs = np.tile(r.z + 1.0, 5)
    cap = over.surface_above(q, zs).reshape(5, n).min(axis=0) - r.z - OVER_GAP
    # smooth along the tube (no steps in the vault): the lowest cap within 3 m
    capw = np.array([cap[max(0, k - 3):k + 4].min() for k in range(n)])
    crown = np.clip(capw - 0.1, CROWN_MIN, CROWN)
    roof = np.clip(capw, crown + 0.05, CROWN + 0.6)
    return crown, roof, capw


def _under_streets(cw, ri, xy, zlo, ztop):
    """Top heights (one per point xy) of a box wall / roof piece standing from zlo up to ztop, lowered to
    5 cm under every other carriageway that covers the point within the wall rule's band (WALL_LOW ..
    WALL_HEAD above that street): nothing of it stands in a street."""
    from . import validate as V
    xy = np.asarray(xy, float).reshape(-1, 2)
    lo, top = np.asarray(zlo, float), np.array(ztop, float)
    pr = cw._pairs(xy, lo, top)
    if pr is None:
        return tuple(top)
    P, R_, zr = pr
    m = (R_ != ri) & (lo[P] < zr + V.WALL_HEAD) & (top[P] > zr + V.WALL_LOW)
    for k, z in zip(P[m], zr[m]):
        top[k] = min(top[k], z - 0.05)
    return tuple(top)


def _in_street(cw, ri, xy, zlo, zhi) -> bool:
    """Does a solid from zlo to zhi at any of the points xy stand in another road's carriageway (the wall
    rule's band, validate.WALL_LOW .. WALL_HEAD above that road)?"""
    from . import validate as V
    xy = np.asarray(xy, float).reshape(-1, 2)
    lo, hi = np.full(len(xy), float(zlo)), np.full(len(xy), float(zhi))
    pr = cw._pairs(xy, lo, hi)
    if pr is None:
        return False
    P, R_, zr = pr
    return bool(((R_ != ri) & (lo[P] < zr + V.WALL_HEAD) & (hi[P] > zr + V.WALL_LOW)).any())


def tunnels(roads):
    return [ri for ri, r in enumerate(roads) if r.tunnel and r.z is not None and len(r.pts) >= 2
            and (r.keep is None or r.keep.any())]


def _open_ends(roads, ids):
    """Per tunnel road: (start open, end open). An end that meets another tunnel piece is inside."""
    ends = {ri: (roads[ri].pts[0], roads[ri].pts[-1]) for ri in ids}
    out = {}
    for ri in ids:
        flags = []
        for p in ends[ri]:
            inner = any(np.linalg.norm(p - q) < 1.0 for rj in ids if rj != ri for q in ends[rj])
            flags.append(not inner)
        out[ri] = tuple(flags)
    return out


def _inside_others(roads, ids, ri, outline):
    """inside(q (k, 3)) -> bool per point: within the clear space of another tube. Where tubes fork, the wall
    of one ran on into the lane of the other, down to 1 m from its middle (Bern, Kleine Westtangente).
    outline: {road: cross sections per point}, x across, z above the road."""
    r = roads[ri]
    lo, hi = r.pts.min(axis=0) - 12, r.pts.max(axis=0) + 12
    near = [k for k in ids if k != ri and (roads[k].pts.min(axis=0) < hi).all() and (roads[k].pts.max(axis=0) > lo).all()]
    if not near:
        return None

    def inside(q):
        q = np.asarray(q, float).reshape(-1, 3)
        out = np.zeros(len(q), bool)
        m = np.arange(len(q))
        for k in near:
            o = roads[k]
            t, dist, off = roads_mod._project_many(q[:, :2], o.pts[:-1], o.pts[1:])
            i = dist.argmin(axis=1)
            tt = t[m, i]
            beyond = (dist[m, i] > np.abs(off[m, i]) + 0.05)        # (past its end: not in it)
            z = q[:, 2] - (o.z[i] + np.clip(tt, 0, 1) * (o.z[i + 1] - o.z[i]))
            for j in np.flatnonzero(~beyond & (z > -0.6) & (dist[m, i] < 12)):
                sec = outline[k][i[j]]
                x = np.array([p[0] for p in sec])
                x0, a = float(np.abs(x).max()), float(dist[j, i[j]])
                if a > x0 - 0.12:
                    continue
                arch = sorted((p[0], p[1]) for p in sec[1:-1])
                top = np.interp(a, [p[0] for p in arch], [p[1] for p in arch])
                out[j] |= bool(z[j] < top - 0.05)
        return out
    return inside


def _outline(r, left, over):
    """(cross section per point, crown, roof, cap) of a tube: as wide as its ribbon, under the streets above."""
    crown, roof, capw = _headroom(r, left, over)
    half = r.hw + WALK
    sec = _section(half)
    fl = r.flare if r.flare is not None and len(r.flare) == len(r.pts) else np.zeros(len(r.pts))
    return [sec if f < 0.01 and c >= CROWN else _section(half + f, c) for f, c in zip(fl, crown)], crown, roof, capw


def floors(roads) -> Mesh:
    """The service walkway between carriageway and tube wall (and MOUTH out of an open portal, where the
    ground is cut out): there was nothing at all, a wheel beside the lane dropped into the void. Part of
    the footway material, so it is drivable; its inner edge lies under the carriageway's edge."""
    mesh = Mesh()
    ids = tunnels(roads)
    opened = _open_ends(roads, ids)
    for ri in ids:
        r = roads[ri]
        n = len(r.pts)
        d = r.dirs()
        left = np.column_stack([-d[:, 1], d[:, 0]])
        fl = r.flare if r.flare is not None and len(r.flare) == n else np.zeros(n)
        sel = np.arange(n)
        pts, zoff = np.asarray(r.pts, float), 0.05
        for side in (-1.0, 1.0):
            inner, outer = r.hw + fl - 0.4, r.hw + fl + WALK + 0.05
            zi = r.cross_z(sel, (side * inner)[:, None])[:, 0] - zoff
            zo = r.cross_z(sel, (side * (r.hw + fl))[:, None])[:, 0] - zoff
            a = np.column_stack([pts + left * (side * inner)[:, None], zi])
            b = np.column_stack([pts + left * (side * outer)[:, None], zo])
            if opened[ri][0]:
                e = np.r_[-d[0] * MOUTH, 0.0]
                a, b = np.vstack([a[:1] + e, a]), np.vstack([b[:1] + e, b])
            if opened[ri][1]:
                e = np.r_[d[-1] * MOUTH, 0.0]
                a, b = np.vstack([a, a[-1:] + e]), np.vstack([b, b[-1:] + e])
            s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(a[:, :2], axis=0), axis=1))]
            # not over the lane of the next tube at a fork, nor beyond the line where this one is cut there
            # (at the same level the strip may run on under the other lane: it is 5 cm lower)
            q = np.concatenate([a[:, :2] * (1 - w) + b[:, :2] * w for w in (0.35, 0.7, 1.0)])
            zq = np.tile(a[:, 2], 3)
            taken = np.zeros(len(q), bool)
            for rj in ids:
                o = roads[rj]
                if rj == ri or (o.pts.min(axis=0) - o.hw - 4 > q.max(axis=0)).any() \
                        or (o.pts.max(axis=0) + o.hw + 4 < q.min(axis=0)).any():
                    continue
                t, dist, _ = roads_mod._project_many(q, o.pts[:-1], o.pts[1:])
                fo = o.flare if o.flare is not None and len(o.flare) == len(o.pts) else np.zeros(len(o.pts))
                k = dist.argmin(axis=1)
                m = np.arange(len(q))
                zo = o.z[k] + np.clip(t[m, k], 0, 1) * (o.z[k + 1] - o.z[k])
                taken |= (dist[m, k] < o.hw + fo[k]) & (np.abs(zo - zq) > roads_mod.FORK_LEVEL)
            taken = taken.reshape(3, -1).any(axis=0)
            if getattr(r, "cut", None) is not None and len(r.cut) == n:
                first = 1 if opened[ri][0] else 0
                c = r.cut[:, 1 if side > 0 else 0]
                j = r.cut_other[:, 1 if side > 0 else 0]
                apart = np.array([np.isfinite(v) and o >= 0 and abs(roads_mod._surface_at_pts(roads[o], pts[i:i + 1])[0] - r.z[i])
                                  > roads_mod.FORK_LEVEL for i, (v, o) in enumerate(zip(c, j))], bool)
                taken[first:first + n] |= apart
            for i in range(len(a) - 1):
                if taken[i] or taken[i + 1]:
                    continue
                roads_mod._face(mesh, "sw_walk", [tuple(a[i]), tuple(a[i + 1]), tuple(b[i + 1]), tuple(b[i])], (0, 0, 1),
                                [(0, s[i] / 2), (0, s[i + 1] / 2), (0.65, s[i + 1] / 2), (0.65, s[i] / 2)])
    return mesh


def structures(roads, ground, log=print) -> Mesh:
    """Tube, portals and lamps of every tunnel. ground(x, y) -> terrain height (or None)."""
    mesh = Mesh()
    ids = tunnels(roads)
    if not ids:
        return mesh
    opened = _open_ends(roads, ids)
    length = 0.0
    from . import validate
    over = validate.Carriageways(roads, inset=-0.3)
    walls = validate.Carriageways(roads, inset=validate.WALL_INSET - 0.4)    # (the wall rule's, a bit wider)
    low = 0
    shapes = {}
    for ri in ids:
        d = roads[ri].dirs()
        shapes[ri] = _outline(roads[ri], np.column_stack([-d[:, 1], d[:, 0]]), over)
    outline = {k: v[0] for k, v in shapes.items()}
    for ri in ids:
        r = roads[ri]
        d = r.dirs()
        left = np.column_stack([-d[:, 1], d[:, 0]])
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(r.pts, axis=0), axis=1))])
        length += s[-1]
        secs, crown, roof, capw = shapes[ri]
        inside = _inside_others(roads, ids, ri, outline)
        low += int((crown < CROWN - 0.01).any())
        half = r.hw + WALK
        sec = _section(half)
        perim = np.concatenate([[0.0], np.cumsum([math.dist(a, b) for a, b in zip(sec[:-1], sec[1:])])])
        # the tube is as wide as the ribbon in it: hw + flare (width steps eased by roads._taper)
        fl = r.flare if r.flare is not None and len(r.flare) == len(r.pts) else np.zeros(len(r.pts))
        for i in range(len(r.pts) - 1):
            j = i + 1
            if inside is not None:
                ring = [[(*(r.pts[e] + left[e] * -o), r.z[e] + z) for o, z in secs[e]] for e in (i, j)]
                in_a, in_b = inside(ring[0]), inside(ring[1])
            for k in range(len(sec) - 1):
                (oa, za), (ob, zb) = secs[i][k], secs[i][k + 1]
                (oa2, za2), (ob2, zb2) = secs[j][k], secs[j][k + 1]
                q = [(*(r.pts[i] + left[i] * -oa), r.z[i] + za), (*(r.pts[j] + left[j] * -oa2), r.z[j] + za2),
                     (*(r.pts[j] + left[j] * -ob2), r.z[j] + zb2), (*(r.pts[i] + left[i] * -ob), r.z[i] + zb)]
                if inside is not None and in_a[k] and in_a[k + 1] and in_b[k] and in_b[k + 1]:
                    continue                # (open to the tube it merges with)
                # normal towards the tube axis (the inside is what is seen)
                want = np.r_[left[i] * ((oa + ob) / 2), CROWN / 2 - (za + zb) / 2]
                roads_mod._face(mesh, "irl_tunnel", q, want,
                                [(s[i] / 4, perim[k] / 4), (s[j] / 4, perim[k] / 4),
                                 (s[j] / 4, perim[k + 1] / 4), (s[i] / 4, perim[k + 1] / 4)])
        if getattr(r, "underpass", False):
            # outside of the box: walls up to the roof and a roof slab (seen from the street beside it);
            # where another carriageway runs over or beside the box (a street at grade beside a shallow
            # city underpass) the wall / roof stays under that street (Bern: 1000+ box triangles stood
            # in the streets beside and over the underpasses and were cut out by the wall rule, round B)
            for i in range(len(r.pts) - 1):
                j = i + 1
                for side in (-1.0, 1.0):
                    o, o2 = side * (half + fl[i] + 0.4), side * (half + fl[j] + 0.4)
                    pa, pb = r.pts[i] + left[i] * o, r.pts[j] + left[j] * o2
                    za, zb = r.z[i] - 0.5, r.z[j] - 0.5
                    if inside is not None and inside([(*pa, r.z[i] + 1.5), (*pb, r.z[j] + 1.5)]).all():
                        continue            # (stood in the lane of the tube that forks off here)
                    ta, tb = _under_streets(walls, ri, (pa, pb), (za, zb), (r.z[i] + roof[i], r.z[j] + roof[j]))
                    if ta - za < 0.2 and tb - zb < 0.2:
                        continue
                    q = [(*pa, za), (*pb, zb), (*pb, max(tb, zb)), (*pa, max(ta, za))]
                    roads_mod._face(mesh, "irl_concrete", q, np.r_[left[i] * side, 0.0],
                                    [(s[i] / 2.5, 0), (s[j] / 2.5, 0), (s[j] / 2.5, 2.6), (s[i] / 2.5, 2.6)])
                a0, a1 = r.pts[i] - left[i] * (half + fl[i] + 0.4), r.pts[i] + left[i] * (half + fl[i] + 0.4)
                b0, b1 = r.pts[j] - left[j] * (half + fl[j] + 0.4), r.pts[j] + left[j] * (half + fl[j] + 0.4)
                zi, zj = r.z[i] + roof[i], r.z[j] + roof[j]
                for (p0, p1, q0, q1) in ((a0, r.pts[i], b0, r.pts[j]), (r.pts[i], a1, r.pts[j], b1)):
                    # (each half of the slab: under a street crossing or touching it)
                    ti, tj = _under_streets(walls, ri, ((p0 + p1) / 2, (q0 + q1) / 2), (r.z[i], r.z[j]), (zi, zj))
                    roads_mod._face(mesh, "irl_concrete", [(*p0, ti), (*q0, tj), (*q1, tj), (*p1, ti)], (0, 0, 1),
                                    [(s[i] / 2.5, 0), (s[j] / 2.5, 0), (s[j] / 2.5, 2), (s[i] / 2.5, 2)])
        # lamps: a strip on the ceiling every LAMP_EVERY metres, slightly off the crown
        for at in np.arange(LAMP_EVERY / 2, s[-1], LAMP_EVERY):
            i = min(int(np.searchsorted(s, at)), len(r.pts) - 1)
            c, t, n = r.pts[i], d[i], left[i]
            z = r.z[i] + crown[i] - 0.08
            for side in (-0.9, 0.9):
                o = c + n * side
                q = [(*(o - t * 0.6 - n * 0.12), z), (*(o + t * 0.6 - n * 0.12), z),
                     (*(o + t * 0.6 + n * 0.12), z), (*(o - t * 0.6 + n * 0.12), z)]
                roads_mod._face(mesh, "irl_tunnel_lamp", q, (0, 0, -1), [(0, 0), (1, 0), (1, 1), (0, 1)])
        # portal walls at the open ends: from the tube outline out to PORTAL_W beyond it and up
        # above the hill, so the terrain that dips towards the portal never shows a gap
        for end, (at, sgn) in enumerate(((0, -1.0), (len(r.pts) - 1, 1.0))):
            if not opened[ri][end]:
                continue
            c, t, n, zr = r.pts[at], d[at] * sgn, left[at], r.z[at]
            hp, sp = half + fl[at], secs[at]          # (the tube's own outline at this end)
            outer = hp + PORTAL_W
            tops = [ground(*(c + n * o)) for o in np.linspace(-outer, outer, 9)]
            tops = [v for v in tops if v is not None and np.isfinite(v)]
            top = max([zr + CROWN + 1.0] + [v + 0.5 for v in tops])
            top = max(min(top, zr + capw[at]), zr + crown[at] + 0.05)     # (never out of a street above)
            if getattr(r, "underpass", False):
                top = zr + roof[at]              # flush with the box roof
                outer = hp + 0.4
            out = (t[0], t[1], 0.0)
            # side pillars
            for side in (-1.0, 1.0):
                a, b = c + n * side * hp, c + n * side * outer
                roads_mod._face(mesh, "irl_concrete", [(*a, zr - 0.5), (*b, zr - 0.5), (*b, top), (*a, top)], out,
                                [(0, 0), (PORTAL_W / 2, 0), (PORTAL_W / 2, (top - zr) / 2), (0, (top - zr) / 2)])
            # lintel over the arch: quads from each arch point up to the top
            for (oa, za), (ob, zb) in zip(sp[1:-2], sp[2:-1]):
                pa, pb = c - n * oa, c - n * ob
                roads_mod._face(mesh, "irl_concrete", [(*pa, zr + za), (*pb, zr + zb), (*pb, top), (*pa, top)], out,
                                [(oa / 2, 0), (ob / 2, 0), (ob / 2, 1), (oa / 2, 1)])
            # the coping on top
            a, b = c - n * outer, c + n * outer
            back = -np.r_[t, 0.0] * 0.6
            deep = back[:2] * ((WING_BACK + 0.15) / 0.6)      # as deep as the terrain is lowered behind it
            # (the collar: from the wall's top back onto the hill, however steep; one looked through the hill
            # above the portal where the ground rose faster than the flat coping reached)
            os_c = np.linspace(-outer, outer, max(3, int(2 * outer / 1.0) + 1))
            capz = zr + capw[at]
            rear = []
            for o in os_c:
                g = [ground(*(c + n * o - t * k)) for k in (COLLAR - 0.6, COLLAR)]
                g = [v for v in g if v is not None and np.isfinite(v)]
                rear.append(min(max([top] + [v + 0.12 for v in g]), max(capz, top)))
            for k in range(len(os_c) - 1):
                p0, p1 = c + n * os_c[k], c + n * os_c[k + 1]
                q0, q1 = p0 - t * COLLAR, p1 - t * COLLAR
                roads_mod._face(mesh, "irl_concrete", [(*p0, top), (*p1, top), (*q1, rear[k + 1]), (*q0, rear[k])], (0, 0, 1),
                                [(os_c[k] / 2.5, 0), (os_c[k + 1] / 2.5, 0), (os_c[k + 1] / 2.5, 1.4), (os_c[k] / 2.5, 1.4)])
            for p0, rz, sg in ((a, rear[0], -1.0), (b, rear[-1], 1.0)):       # its sides
                q0 = p0 - t * COLLAR
                roads_mod._face(mesh, "irl_concrete", [(*p0, top - 1.5), (*q0, top - 1.5), (*q0, rz), (*p0, top)],
                                (*(n * sg), 0.0), [(0, 0), (1.4, 0), (1.4, 0.6), (0, 0.6)])
            cb = max(top - 2.0, zr + crown[at] + 0.05)     # (the block's back hangs over the tube: never into it)
            roads_mod._face(mesh, "irl_concrete", [(*(a + deep), top), (*(b + deep), top), (*(b + deep), cb),
                                                   (*(a + deep), cb)], tuple(-np.r_[t, 0.0]),
                            [(0, 0), (outer, 0), (outer, 0.8), (0, 0.8)])
            # wing walls along the hill's face (portal_wings), slightly in front of the portal plane
            for side in (-1.0, 1.0):
                wing = getattr(r, "wings", {}).get((end, side))
                if wing is None:
                    continue
                os_, tops = wing
                f = np.r_[t, 0.0][:2] * 0.05
                for k in range(len(os_) - 1):
                    a, b = c + n * side * os_[k] + f, c + n * side * os_[k + 1] + f
                    za, zb = tops[k], tops[k + 1]
                    q = [(*a, zr - 0.5), (*b, zr - 0.5), (*b, zb), (*a, za)]
                    if side < 0:
                        q = [q[1], q[0], q[3], q[2]]
                    roads_mod._face(mesh, "irl_concrete", q, out,
                                    [(os_[k] / 2.5, (zr - 0.5) / 2.5), (os_[k + 1] / 2.5, (zr - 0.5) / 2.5),
                                     (os_[k + 1] / 2.5, zb / 2.5), (os_[k] / 2.5, za / 2.5)])
                    a1, b1 = a + back[:2] * ((WING_BACK + 0.15) / 0.6), b + back[:2] * ((WING_BACK + 0.15) / 0.6)
                    roads_mod._face(mesh, "irl_concrete", [(*a, za), (*b, zb), (*b1, zb), (*a1, za)], (0, 0, 1),
                                    [(0, 0), (1, 0), (1, 0.1), (0, 0.1)])
                    bq = [(*b1, zb), (*a1, za), (*a1, za - 1.5), (*b1, zb - 1.5)]       # back of the block, into the bank
                    if side < 0:
                        bq = [bq[1], bq[0], bq[3], bq[2]]
                    roads_mod._face(mesh, "irl_concrete", bq, tuple(-np.r_[t, 0.0]),
                                    [(0, 0), (1, 0), (1, 0.6), (0, 0.6)])
    log(f"Tunnels: {len(ids)} pieces, {length:.0f} m of tube" + (f", {low} lower under a street above" if low else ""))
    return mesh


TUBE_LOW = -0.2     # m: building parts from this far under a tunnel road ...
TUBE_HEAD = CROWN + 0.3   # ... up to this above it are cut out of the tube's space (wall + walkway + 0.2 m)


def _tube_space(roads):
    """validate.Carriageways over the tunnels (passages under houses, underpasses included), as wide as the
    tube (half width + walkway + flare + 0.2 m) and as high as its vault: hits() / near() test TUBE_LOW..
    TUBE_HEAD above the road instead of the wall rule's band (cut_out_walls works on it unchanged)."""
    from . import validate as V

    class TubeSpace(V.Carriageways):
        def _shift(self, zlo, zhi):
            return (np.asarray(zlo, float) - (TUBE_HEAD - V.WALL_HEAD),
                    np.asarray(zhi, float) - (TUBE_LOW - V.WALL_LOW))

        def near(self, lo, hi, zlo, zhi):
            a, b = self._shift(zlo, zhi)
            return super().near(lo, hi, a, b)

        def hits(self, xy, zlo, zhi=None, want_road=False):
            xy = np.asarray(xy, float).reshape(-1, 2)
            zlo = np.broadcast_to(np.asarray(zlo, float), (len(xy),))
            zhi = zlo if zhi is None else np.broadcast_to(np.asarray(zhi, float), (len(xy),))
            hit = np.zeros(len(xy), bool)
            if len(xy) and self:
                a, b = self._shift(zlo, zhi)
                pairs = self._pairs(xy, a, b)
                if pairs is not None:
                    P, _, zr = pairs
                    h = (zlo[P] < zr + TUBE_HEAD) & (zhi[P] > zr + TUBE_LOW)
                    hit[P[h]] = True
            return (hit, np.full(len(xy), -1)) if want_road else hit

    return TubeSpace(roads, which=tunnels(roads), inset=-(WALK + 0.2))


def clear_buildings(chunks, roads, log=print) -> int:
    """No house wall, plinth, roof or window inside a tunnel's tube: a surveyed building over a road passage
    (Bern, Kleine Westtangente under the station: a wall 28 m2 across the carriageway in the tube) keeps its
    upper floors, the passage under it is open. The wall rule (validate.walls_in_roads) only clears 0.1-4 m
    above a road and leaves wall pieces in the vault above. chunks: {key: (Mesh, (ox, oy))} (all parts,
    details too). Returns the number of triangles dropped."""
    from . import validate as V
    if not tunnels(roads):
        return 0
    space = _tube_space(roads)
    if not space:
        return 0
    dropped = 0
    for mesh, off in chunks.values():
        for mat, part in list(mesh.parts.items()):
            if not part.indices:
                continue
            _, d = V.cut_out_walls(part, space, off)
            dropped += d
            if not part.indices:
                del mesh.parts[mat]
    if dropped:
        log(f"Buildings: {dropped} pieces cut out of tunnel tubes (passages under houses)")
    return dropped


UNDERPASS_SIDE = (2.0, 7.0)   # m beyond the tube wall where the ground beside a tunnel is looked at


def _mark_underpasses(tiles, roads, ids):
    """A "tunnel" whose ground beside it stays below the crown is an underpass (under a railway or a
    road deck the terrain model does not hold, Zürich Hardturm): raising the terrain over it made a
    narrow jagged ridge with spikes in the portals. Those get a concrete box instead (Road.underpass)."""
    for ri in ids:
        r = roads[ri]
        d = r.dirs()
        left = np.column_stack([-d[:, 1], d[:, 0]])
        half = r.hw + WALK
        samples, need = [], []
        for i in range(1, len(r.pts) - 1) if len(r.pts) > 2 else range(len(r.pts)):
            for o in np.linspace(half + UNDERPASS_SIDE[0], half + UNDERPASS_SIDE[1], 3):
                for side in (-1.0, 1.0):
                    samples.append(r.pts[i] + left[i] * side * o)
                    need.append(r.z[i] + CROWN)
        if len(r.pts) == 2:      # a straight piece: its middle
            mid = (r.pts[0] + r.pts[1]) / 2
            samples = [mid + left[0] * s * o for o in np.linspace(half + 2, half + 7, 3) for s in (-1, 1)]
            need = [(r.z[0] + r.z[1]) / 2 + CROWN] * len(samples)
        zs = []
        for p, nz in zip(samples, need):
            for t in tiles:
                if t.i * 128 <= p[0] < (t.i + 1) * 128 and t.j * 128 <= p[1] < (t.j + 1) * 128:
                    P = t.positions
                    k = int(np.argmin(np.abs(P[:, 0] - p[0]) + np.abs(P[:, 1] - p[1])))
                    zs.append(P[k, 2] - nz)
                    break
        r.underpass = bool(zs) and float(np.median(zs)) < 0.0


def raise_terrain(tiles, roads) -> int:
    """Terrain vertices over a tube (between its portals) are kept COVER above its crown: the hill
    dips towards a portal and would poke into the tube. Same rule for every tile, so shared border
    vertices stay equal. Returns the number of vertices moved."""
    ids = tunnels(roads)
    if not ids:
        return 0
    _mark_underpasses(tiles, roads, ids)
    ids = [ri for ri in ids if not getattr(roads[ri], "underpass", False)]
    moved = 0
    for tile in tiles:
        P = tile.positions
        lo, hi = P[:, :2].min(axis=0), P[:, :2].max(axis=0)
        raised = np.zeros(len(P), bool)
        beyond = np.zeros(len(P), bool)     # in the tube's lane just outside a portal
        mouth = np.zeros(len(P), bool)      # in the tube's lane within MOUTH of a portal (both sides)
        for ri in ids:
            r = roads[ri]
            reach = r.hw + WALK + 0.6
            box = reach + FLANK
            if (r.pts[:, 0].max() + box < lo[0] or r.pts[:, 0].min() - box > hi[0]
                    or r.pts[:, 1].max() + box < lo[1] or r.pts[:, 1].min() - box > hi[1]):
                continue
            for si in range(len(r.pts) - 1):
                a, b = r.pts[si], r.pts[si + 1]
                m = np.all((P[:, :2] >= np.minimum(a, b) - box) & (P[:, :2] <= np.maximum(a, b) + box), axis=1)
                if not m.any():
                    continue
                idx = np.where(m)[0]
                t, dist, _ = roads_mod._project(P[idx, :2], a, b)
                # only alongside the segment (t strictly inside at the tunnel's own ends: the portal
                # face is the end, the approach cutting in front of it is the ground road's)
                inside = dist < reach
                out = np.zeros(len(idx), bool)
                if si == 0:
                    out |= inside & (t <= 0.0)
                    inside &= t > 0.0
                if si == len(r.pts) - 2:
                    out |= inside & (t >= 1.0)
                    inside &= t < 1.0
                beyond[idx[out]] = True
                seg_len = max(float(np.hypot(*(b - a))), 1e-6)
                near_end = np.zeros(len(idx), bool)
                if si == 0:
                    near_end |= (t * seg_len < MOUTH_IN) & (t * seg_len > -MOUTH)
                if si == len(r.pts) - 2:
                    near_end |= ((1.0 - t) * seg_len < MOUTH_IN) & ((1.0 - t) * seg_len > -MOUTH)
                mouth[idx[(dist < reach - 0.3) & near_end]] = True
                need = r.z[si] + t * (r.z[si + 1] - r.z[si]) + CROWN + COVER
                up = inside & (P[idx, 2] < need)
                if up.any():
                    P[idx[up], 2] = need[up]
                    raised[idx[up]] = True
                    moved += int(up.sum())
                # beside the tube the hill falls away at SLOPE (an embankment), not straight down from
                # its edge: the narrow raised ridge had torn rock faces beside the portals
                side = (dist >= reach) & (dist < reach + FLANK) & (t > 0.0) & (t < 1.0)
                if side.any():
                    want = need - (dist - reach) * SLOPE
                    up2 = side & (P[idx, 2] < want)
                    if up2.any():
                        P[idx[up2], 2] = want[up2]
                        raised[idx[up2]] = True
                        moved += int(up2.sum())
        # Triangles from the raised hill down to the ground in front of a portal cross the portal
        # plane: inside the opening they were a slanted wedge. They are cut out (the portal wall
        # covers the hole beside the opening, the approach road the one under it).
        # Also every triangle touching the lane right at a portal: the road clearing later pulls those
        # vertices under the approach road, and the triangles from them up to the raised hill stood as
        # tall spikes in the opening (Zürich Hardturm). The portal wall and the road cover the hole.
        both = raised & ~beyond
        tri = tile.indices
        cut = np.zeros(len(tri), bool)
        if both.any() and beyond.any():
            cut |= both[tri].any(axis=1) & beyond[tri].any(axis=1)
        if mouth.any():
            cut |= mouth[tri].any(axis=1)
        if cut.any():
            tile.indices = tri[~cut]
            tile.mouth = np.asarray(tri[cut]).reshape(-1, 3)       # (mouth_floors closes the hole)
    return moved


def _way_there(near, q, z) -> bool:
    """Is q in a tube or on a carriageway at about this height? (Not beyond the end of a road.)"""
    for p, h, r in near:
        t, dist, _ = roads_mod._project_many(np.asarray(q, float)[None], p[:-1], p[1:])
        k = int(dist[0].argmin())
        u = float(t[0, k])
        if (k == 0 and u <= 0.0) or (k == len(p) - 2 and u >= 1.0):
            continue
        if dist[0, k] < r.hw + (WALK if r.tunnel else 0.0) and abs(h[k] + u * (h[k + 1] - h[k]) - z) < 1.5:
            return True
    return False


def mouth_floors(tiles, roads) -> Mesh:
    """The ground cut out at the portals comes back as a concrete floor just under the road, with walls up to the
    ground round it: beside the approach one looked through the hole under the whole world."""
    mesh = Mesh()
    ids = [ri for ri in tunnels(roads)]
    if not ids or not any(getattr(t, "mouth", None) is not None for t in tiles):
        return mesh
    lines = [(np.asarray(r.pts, float), np.asarray(r.z, float), r) for r in roads if r.z is not None and len(r.pts) > 1]
    for t in tiles:
        I = getattr(t, "mouth", None)
        if I is None or not len(I):
            continue
        P = np.asarray(t.positions, float)
        c = P[I].mean(axis=1)
        lo, hi = c[:, :2].min(axis=0) - 12, c[:, :2].max(axis=0) + 12
        near = [(p, z, r) for p, z, r in lines if (p.max(axis=0) > lo).all() and (p.min(axis=0) < hi).all()]
        used = np.unique(I)
        low = np.full(len(P), np.inf)            # the floor per vertex
        lane = np.zeros(len(P), bool)
        for v in used:
            q, best = P[v, :2], None
            for p, z, r in near:
                if not r.tunnel:
                    continue
                d = np.hypot(*(p - q).T)
                k = int(d.argmin())
                if best is None or d[k] < best[0]:
                    best = (float(d[k]), float(z[k]), r)
            if best is None or best[0] > 14.0:
                continue
            zs = [best[1]]
            for p, z, r in near:
                d = np.hypot(*(p - q).T)
                m = (d < r.hw + 2.5) & (np.abs(z - best[1]) < 1.5)
                if m.any():
                    zs.append(float(z[m].min()) - 0.02 * r.hw)
            low[v] = min(min(zs) - 0.10, P[v, 2])
            lane[v] = best[0] < best[2].hw + WALK - 0.1
        cnt = {}
        for tri in I.tolist():
            if not np.isfinite(low[tri]).all():
                continue
            pts = [(P[v, 0], P[v, 1], low[v]) for v in tri]
            if np.cross(np.subtract(pts[1], pts[0]), np.subtract(pts[2], pts[0]))[2] < 0:
                pts = pts[::-1]
            mesh.add_tri("irl_concrete", pts, (0, 0, 1), [(x / 2.5, y / 2.5) for x, y, _ in pts])
            for a, b in zip(tri, tri[1:] + tri[:1]):
                k = (min(a, b), max(a, b))
                cnt[k] = None if k in cnt else (a, b)
        for e in cnt.values():
            if e is None:
                continue
            a, b = e
            if P[a, 2] - low[a] < 0.03 and P[b, 2] - low[b] < 0.03:
                continue
            if lane[a] and lane[b] and _way_there(near, (P[a, :2] + P[b, :2]) / 2, (low[a] + low[b]) / 2):
                continue                         # (across a tube or a road that runs on: never a wall there)
            q = [(*P[a, :2], low[a]), (*P[b, :2], low[b]), (*P[b, :2], P[b, 2] + 0.02), (*P[a, :2], P[a, 2] + 0.02)]
            d = P[b, :2] - P[a, :2]
            L = float(np.hypot(*d))
            if L > 0.01:
                nx, ny = -d[1] / L * 0.05, d[0] / L * 0.05       # (5 cm in front: the paving's apron stands there too)
                q = [(x + nx, y + ny, z) for x, y, z in q]
                roads_mod._face(mesh, "irl_concrete", q, (-d[1] / L, d[0] / L, 0.0),
                                [(0, q[0][2] / 2.5), (L / 2.5, q[1][2] / 2.5), (L / 2.5, q[2][2] / 2.5), (0, q[3][2] / 2.5)])
    return mesh


TUBE_FREE = 3.8     # m above the road in a tube that no ground may reach into


def _same(old, new):
    """(mesh parts keep a list of triples, terrain tiles an array)"""
    return [tuple(q) for q in new.tolist()] if isinstance(old, list) else new


def clear_tubes(tiles, roads, log=print, what="ground") -> int:
    """Last look at the finished ground: triangles standing in the lane of a tunnel or underpass (and MOUTH
    in front of it) are cut out. Under a square no hill is raised, there the slope from the square down
    to the approach hung 1.7 m over the lane inside the mouth (Bern). Returns the triangles cut."""
    w7 = np.array([(1, 0, 0), (0, 1, 0), (0, 0, 1), (.5, .5, 0), (0, .5, .5), (.5, 0, .5), (1 / 3, 1 / 3, 1 / 3)], float)
    w_tall = np.array([(a, b, 24 - a - b) for a in range(25) for b in range(25 - a)], float) / 24
    cut = 0
    lines = []
    for ri in tunnels(roads):
        r = roads[ri]
        p, z = np.asarray(r.pts, float), np.asarray(r.z, float)
        d0, d1 = p[0] - p[1], p[-1] - p[-2]
        p = np.vstack([p[0] + d0 / max(np.hypot(*d0), 1e-6) * MOUTH, p, p[-1] + d1 / max(np.hypot(*d1), 1e-6) * MOUTH])
        lines.append((p, np.r_[z[0], z, z[-1]], r.hw - 0.1))
    for t in tiles:
        P = np.asarray(t.positions, float)
        I = np.asarray(t.indices).reshape(-1, 3)
        if not len(I) or not lines:
            continue
        lo, hi = P[:, :2].min(axis=0), P[:, :2].max(axis=0)
        bad = np.zeros(len(I), bool)
        for p, z, hw in lines:
            if (p.max(axis=0) + hw + WALK < lo).any() or (p.min(axis=0) - hw - WALK > hi).any():
                continue
            T = P[I]
            k = np.flatnonzero((T[..., :2].max(axis=1) >= p.min(axis=0) - hw - WALK).all(axis=1)
                               & (T[..., :2].min(axis=1) <= p.max(axis=0) + hw + WALK).all(axis=1)
                               & (T[..., 2].min(axis=1) < z.max() + TUBE_FREE) & (T[..., 2].max(axis=1) > z.min()))
            # (a tall sliver from a square down past the tube has hardly any of its area at the lane's height: many
            # samples, and out to the tube's wall; as spikes they stood in the lane under a station)
            tall = np.ptp(T[k][..., 2], axis=1) > 1.5
            for kk, w, wide in [(k[~tall][c:c + 4000], w7, 0.0) for c in range(0, (~tall).sum(), 4000)] \
                    + [(k[tall][c:c + 300], w_tall, WALK) for c in range(0, tall.sum(), 300)]:
                q = np.einsum("sv,tvk->tsk", w, T[kk])
                f = q.reshape(-1, 3)
                tt, dist, _ = roads_mod._project_many(f[:, :2], p[:-1], p[1:])
                s = dist.argmin(axis=1)
                n = np.arange(len(f))
                u = tt[n, s]
                h = f[:, 2] - (z[s] + u * (z[s + 1] - z[s]))
                end = ((s == 0) & (u <= 0)) | ((s == len(p) - 2) & (u >= 1))
                bad[kk] |= ((dist[n, s] < hw + wide) & ~end & (h > 0.12) & (h < TUBE_FREE)).reshape(len(kk), -1).any(axis=1)
        if bad.any():
            I = np.asarray(t.indices).reshape(-1, 3)
            if what == "ground":           # (right at a portal: closed again by mouth_floors)
                ends = np.concatenate([p[[1, -2]] for p, _, _ in lines])
                c = np.asarray(P)[I[bad]].mean(axis=1)[:, :2]
                by = np.hypot(c[:, None, 0] - ends[None, :, 0], c[:, None, 1] - ends[None, :, 1]).min(axis=1) < 8.0
                old = getattr(t, "mouth", None)
                t.mouth = I[bad][by] if old is None else np.concatenate([old, I[bad][by]])
            t.indices = _same(t.indices, I[~bad])
            cut += int(bad.sum())
    if cut:
        log(f"Tunnels: {cut} {what} triangles standing in a tube cut out")
    return cut


WING_MAX = 30.0     # m beyond the portal wall that a wing wall may run along the hill's face
WING_STEP = 0.8     # ground this far above the road beside a portal makes a wing
WING_BACK = 1.6     # m behind the wing plane where the terrain is lowered too (the wing is a block that deep)


def portal_wings(tiles, roads, log=print) -> int:
    """Wing walls in the portal plane beside each open portal, as far as the hill beside it stands
    above the road (Zürich Hardturm: the terrain grid made torn rock faces from the plaza up to the
    bank beside the portal). The wall's top follows the ground behind it; terrain right in front of
    the wing goes down to the road. Stores r.wings for structures(); returns the number of wings."""
    from . import validate
    ids = tunnels(roads)          # (underpasses too: their box has portals of its own, round B)
    if not ids:
        return 0
    _, ground = validate._tile_sampler(tiles)
    opened = _open_ends(roads, ids)
    count = 0
    capped = _clear_aprons(tiles, roads, ids, opened)
    if capped:
        log(f"Tunnels: {capped} terrain vertices lowered under the roads in front of portals")
    streets = validate.Carriageways(roads, inset=validate.WALL_INSET - 0.4)
    for ri in ids:
        r = roads[ri]
        r.wings = {}
        d = r.dirs()
        left = np.column_stack([-d[:, 1], d[:, 0]])
        box = getattr(r, "underpass", False)
        for end, (at, sgn) in enumerate(((0, -1.0), (len(r.pts) - 1, 1.0))):
            if not opened[ri][end]:
                continue
            c, t, n, zr = r.pts[at], d[at] * sgn, left[at], float(r.z[at])
            fe = float(r.flare[at]) if r.flare is not None and len(r.flare) == len(r.pts) else 0.0
            half = r.hw + WALK + fe
            outer = half + (0.4 if box else PORTAL_W)     # (as structures(): tube = ribbon; a box's own wall)
            for side in (-1.0, 1.0):
                os_, tops, miss = [], [], 0
                for o in np.arange(outer, outer + WING_MAX, 0.5):
                    gs = [ground(*(c + n * side * o - t * k)) for k in (0.6, 1.5, 2.5)]
                    gs = [g for g in gs if g is not None]
                    g = max(gs) if gs else None
                    # the wing (a block WING_BACK deep) ends where a street runs: Bern Schwellenmattstrasse /
                    # Eigerplatz, the wings ran 15 m along the bank through the street beside the portal
                    blk = np.array([c + n * side * (o + e) - t * k for k in (0.0, 0.9, WING_BACK + 0.15)
                                    for e in (0.0, 0.5)])
                    if _in_street(streets, ri, blk, zr - 0.5, max(zr, g if g is not None else zr) + 0.5):
                        break
                    if g is not None and g - zr > WING_STEP:
                        os_.append(o)
                        tops.append(g + 0.4)
                        miss = 0
                    else:
                        miss += 1
                        if miss >= 3:
                            break
                if not os_ or os_[-1] < outer + 1.0:
                    # no wing: the bank right behind the portal wall still leaned through it (spikes)
                    _clear_front(tiles, c, t, n * side, half + 0.2, outer + 0.5, zr, back=WING_BACK)
                    continue
                o_all = np.arange(outer, os_[-1] + 0.25, 0.5)
                top = np.interp(o_all, os_, tops)
                top = np.array([top[max(0, k - 4):k + 5].max() for k in range(len(top))])      # no steps
                top = np.array([top[max(0, k - 3):k + 4].mean() for k in range(len(top))])
                r.wings[(end, side)] = (o_all, top)
                count += 1
                _clear_front(tiles, c, t, n * side, half + 0.2, o_all[-1] + 0.5, zr)   # (pillar + wing)
                # the bank's grid vertices just behind the wing plane made triangles that leaned through the wall
                # (spikes at its foot): they go down too, the wing's top slab covers the trench behind it
                _clear_front(tiles, c, t, n * side, half + 0.2, o_all[-1] + 0.5, zr, back=WING_BACK)
    if count:
        log(f"Tunnels: {count} wing walls beside portals")
    return count


APRON = 15.0        # m in front of a portal where no terrain may stand above the approach road
APRON_GAP = 0.04    # m kept under it


def _clear_aprons(tiles, roads, ids, opened) -> int:
    """Terrain in front of every open portal, within the drawn carriageways there (any road, side roads
    too), goes APRON_GAP under their surface. The general road clearing keeps terrain under main roads
    only: aerial-photo ground showed through the minor approach road of the Zürich Bullingerstrasse
    underpass in patches (round B). Same rule in every tile: shared border vertices stay equal."""
    from . import validate
    which = [ri for ri in validate.drivable(roads)]
    boxes = []
    for ri in ids:
        r = roads[ri]
        d = r.dirs()
        for end, (at, sgn) in enumerate(((0, -1.0), (len(r.pts) - 1, 1.0))):
            if opened[ri][end]:
                fe = float(r.flare[at]) if r.flare is not None and len(r.flare) == len(r.pts) else 0.0
                boxes.append((r.pts[at], d[at] * sgn, r.hw + WALK + fe + PORTAL_W))
    moved = 0
    for tile in tiles:
        P = tile.positions
        sel = np.zeros(len(P), bool)
        for c, t, w in boxes:
            q = P[:, :2] - c
            along, lat = q @ t, q @ np.array([-t[1], t[0]])
            sel |= (along > -0.3) & (along < APRON) & (np.abs(lat) < w)
        if not sel.any():
            continue
        idx = np.flatnonzero(sel)
        cap = validate._zcap(roads, P[idx, :2], 0.15, APRON_GAP, which=which)
        low = np.isfinite(cap) & (P[idx, 2] > cap)
        if low.any():
            P[idx[low], 2] = cap[low]
            moved += int(low.sum())
    return moved


def _clear_front(tiles, c, t, n, o0, o1, zr, depth=2.5, back=0.1):
    """Terrain in front of a wing (outward along t, up to depth; from `back` behind its plane) between lateral
    o0..o1 goes down to the road."""
    lo = np.minimum.reduce([c + n * o0 - t * (back + 0.3), c + n * o1 + t * depth, c + n * o0 + t * depth, c + n * o1 - t * (back + 0.3)]) - 1
    hi = np.maximum.reduce([c + n * o0 - t * (back + 0.3), c + n * o1 + t * depth, c + n * o0 + t * depth, c + n * o1 - t * (back + 0.3)]) + 1
    for tile in tiles:
        P = tile.positions
        m = (P[:, 0] >= lo[0]) & (P[:, 0] <= hi[0]) & (P[:, 1] >= lo[1]) & (P[:, 1] <= hi[1])
        if not m.any():
            continue
        q = P[m, :2] - c
        along, lat = q @ t, q @ n
        sel = (along > -back) & (along < depth) & (lat > o0) & (lat < o1) & (P[m, 2] > zr)
        if sel.any():
            P[np.flatnonzero(m)[sel], 2] = zr - 0.05
