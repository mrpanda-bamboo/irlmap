"""Portals of railway tunnels: the track ran against the bare hillside and stopped there.

The front wall stands just before the mapped end of the tunnel, with a vaulted opening whose back is dark; the block
behind it reaches into the hill. Tracks side by side share one portal."""

from __future__ import annotations

import numpy as np

from ..mesh import Mesh
from . import tracks
from .roads import _face

FRONT = 1.0          # m before the end of the track
DEEP = 4.0           # m the block reaches into the hill
RECESS = 0.7         # m from the front to the dark back of the opening
ROOM = 2.4           # m beside the outer track axis
SPRING, CROWN = 3.6, 6.0       # m above the rails: where the vault starts, its top
WALL, TOP = 1.8, 7.4           # m of wall beside the opening, its height above the rails
FOOT = 1.2
TOGETHER = 7.0       # m between tracks of one portal
HILL = 3.5           # m the ground behind the end stands above the rails (else: a slab over a station)
ARCH = 14


def ends(ways, net):
    """[(end point, unit direction into the tunnel, rail height)] of the open tracks at tunnel mouths."""
    holes = [(np.asarray(w.pts, float)[[e, (1 if e == 0 else -2)]]) for w in ways
             if w.tags.get("railway") in tracks.GROUND_KINDS and not tracks.is_tram(w)
             and w.tags.get("tunnel") not in (None, "no", "building_passage") and len(w.pts) > 1 for e in (0, -1)]
    out = []
    for w, q, s, h, g in net:
        if tracks.in_street(w) or tracks.is_tram(w) or len(q) < 2:
            continue
        for e, i in ((0, 1), (-1, -2)):
            for a, b in holes:
                if np.hypot(*(q[e] - a)) < 0.6:
                    d = q[e] - q[i]
                    d = d / max(np.hypot(*d), 1e-9)
                    if d @ (b - a) > 0:
                        out.append((np.asarray(q[e], float), d, float(h[e])))
                        break
    return out


def groups(found):
    out = []
    for p, d, z in found:
        for g in out:
            if any(np.hypot(*(p - o)) < TOGETHER and d @ od > 0.9 and abs(z - oz) < 1.0 for o, od, oz in g):
                g.append((p, d, z))
                break
        else:
            out.append([(p, d, z)])
    return out


def build(ways, net, ground, log=print) -> Mesh:
    mesh, n = Mesh(), 0
    for g in groups(ends(ways, net)):
        d = np.mean([x[1] for x in g], axis=0)
        d /= np.hypot(*d)
        side = np.array([-d[1], d[0]])
        c0 = np.mean([x[0] for x in g], axis=0)
        across = [(x[0] - c0) @ side for x in g]
        z = float(np.mean([x[2] for x in g]))
        hill = [tracks._num(ground(*(c0 + d * k))) for k in (6.0, 9.0, 12.0)]
        if not np.nanmax(np.r_[hill, -np.inf]) > z + HILL:
            continue
        along = min((x[0] - c0) @ d for x in g) - FRONT
        c = c0 + side * (min(across) + max(across)) / 2 + d * along
        _portal(mesh, c, d, side, (max(across) - min(across)) / 2 + ROOM, z)
        n += 1
    if n:
        log(f"Railways: {n} tunnel portals")
    return mesh


def _portal(mesh, c, d, side, room, z):
    def at(x, y, h):
        return (*(c + side * x + d * y), z + h)

    def face(mat, pts, want, uv):
        w = side * want[0] + d * want[1]
        _face(mesh, mat, pts, np.array([w[0], w[1], want[2]]), [(u / 2.5, v / 2.5) for u, v in uv])

    out, back = room + WALL, FRONT + DEEP
    a = np.linspace(np.pi, 0.0, ARCH + 1)
    xs, hs = room * np.cos(a), SPRING + (CROWN - SPRING) * np.sin(a)
    for sg in (-1.0, 1.0):
        x0, x1 = sorted((sg * room, sg * out))
        face("irl_concrete", [at(x0, 0, -FOOT), at(x1, 0, -FOOT), at(x1, 0, TOP), at(x0, 0, TOP)], (0, -1, 0),
             [(x0, -FOOT), (x1, -FOOT), (x1, TOP), (x0, TOP)])
        face("irl_concrete", [at(sg * out, 0, -FOOT), at(sg * out, back, -FOOT), at(sg * out, back, TOP), at(sg * out, 0, TOP)],
             (sg, 0, 0), [(0, -FOOT), (back, -FOOT), (back, TOP), (0, TOP)])
        face("irl_concrete", [at(sg * room, 0, -FOOT), at(sg * room, RECESS, -FOOT), at(sg * room, RECESS, SPRING),
                              at(sg * room, 0, SPRING)], (-sg, 0, 0), [(0, -FOOT), (RECESS, -FOOT), (RECESS, SPRING), (0, SPRING)])
    for k in range(ARCH):
        (x0, x1), (h0, h1) = xs[k:k + 2], hs[k:k + 2]
        face("irl_concrete", [at(x0, 0, h0), at(x1, 0, h1), at(x1, 0, TOP), at(x0, 0, TOP)], (0, -1, 0),
             [(x0, h0), (x1, h1), (x1, TOP), (x0, TOP)])
        m = (x0 + x1) / 2 / room
        face("irl_concrete", [at(x0, 0, h0), at(x1, 0, h1), at(x1, RECESS, h1), at(x0, RECESS, h0)], (-m, 0, -1.0),
             [(x0, 0), (x1, 0), (x1, RECESS), (x0, RECESS)])
        face("rw_dark", [at(x0, RECESS, -FOOT), at(x1, RECESS, -FOOT), at(x1, RECESS, h1), at(x0, RECESS, h0)], (0, -1, 0),
             [(x0, -FOOT), (x1, -FOOT), (x1, h1), (x0, h0)])
    face("irl_concrete", [at(-out, 0, TOP), at(out, 0, TOP), at(out, back, TOP), at(-out, back, TOP)], (0, 0, 1),
         [(-out, 0), (out, 0), (out, back), (-out, back)])
    face("irl_concrete", [at(-out, back, -FOOT), at(out, back, -FOOT), at(out, back, TOP), at(-out, back, TOP)], (0, 1, 0),
         [(-out, -FOOT), (out, -FOOT), (out, TOP), (-out, TOP)])
