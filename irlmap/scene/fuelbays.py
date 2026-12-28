"""Bright green parking bays beside the pumps of petrol stations: drive in, stop, and the tank is filled
(acapp/irlmap_hud). They are laid on the finished surfaces, only where a car really fits: level ground, nothing
standing in the bay, one end open to drive in."""

from __future__ import annotations

import numpy as np

from .. import native
from ..mesh import Mesh

WIDTH, LENGTH = 2.4, 5.4
BESIDE = 1.95           # m from the middle of a pump island to the middle of the bay
STEP = 0.3              # m: grid of the painted sheet
LIFT = 0.025
CAR_H = 1.9             # m of free height
UNEVEN = 0.45           # m of height difference within a bay


def spots(pumps):
    """[(centre (2,), direction (2,), height)] beside the islands. pumps: (x, y, z), two per island."""
    out = []
    for a, b in zip(pumps[::2], pumps[1::2]):
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = (b - a)[:2]
        n = np.linalg.norm(d)
        if not 0.5 < n < 6.0:
            continue
        d /= n
        left, mid = np.array([-d[1], d[0]]), (a + b)[:2] / 2
        for s in (1.0, -1.0):
            c, z = mid + left * s * BESIDE, float(a[2])
            for k, (c2, d2, z2) in enumerate(out):        # two islands close together share the bay between them
                if abs(z - z2) < 1.0 and np.linalg.norm(c - c2) < WIDTH + 0.1:
                    out[k] = ((c + c2) / 2, d2, z2)
                    break
            else:
                out.append((c, d, z))
    return out


def build(pumps, ground, solid, log=print):
    """(mesh, [(x, y, z, dx, dy)]). ground: triangles a car stands on; solid: everything that stands about."""
    mesh, bays = Mesh(), []
    if native.lib is None or not pumps:
        return mesh, bays
    base = np.array([*np.asarray(pumps[0], float)[:2], 0.0])
    near = lambda T: T[(np.abs(T[:, 0, None, :2] - np.asarray(pumps, float)[None, :, :2]).max(axis=2) < 60).any(axis=1)]
    ground, solid = near(np.asarray(ground, float)), near(np.asarray(solid, float))
    if not len(ground):
        return mesh, bays
    G = native.Bvh((ground - base).astype(np.float32))
    A = native.Bvh((np.concatenate([ground, solid]) - base).astype(np.float32))
    nu, nv = int(round(WIDTH / STEP)), int(round(LENGTH / STEP))
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1), indexing="ij")
    for c, d, z in spots(pumps):
        left = np.array([-d[1], d[0]])
        q = c + ((u - 0.5) * WIDTH).reshape(-1, 1) * left + ((v - 0.5) * LENGTH).reshape(-1, 1) * d
        org = np.column_stack([q, np.full(len(q), z + CAR_H)]) - base
        t, i, _ = G.cast(org, (0, 0, -1), CAR_H + 1.5)
        ta, _, _ = A.cast(org, (0, 0, -1), CAR_H + 1.5)
        if (i < 0).any() or np.ptp(t) > UNEVEN or (ta < t - 0.12).any():
            continue
        h = z + CAR_H - t
        ends = []
        for s in (1.0, -1.0):                             # one end open for 5 m
            o = np.array([[*(c + left * w), np.median(h) + 0.6] for w in (-0.9, 0.0, 0.9)]) - base
            _, hit, _ = A.cast(o, (*(d * s), 0.0), LENGTH / 2 + 5.0)
            ends.append((hit < 0).all())
        if not any(ends):
            continue
        if not ends[0]:
            d = -d
        part = mesh.part("fs_bay")
        k = len(part.positions)
        part.positions = list(part.positions) + [(*p, zz + LIFT) for p, zz in zip(q.tolist(), h.tolist())]
        part.normals = list(part.normals) + [(0.0, 0.0, 1.0)] * len(q)
        part.uvs = list(part.uvs) + list(zip(u.ravel().tolist(), v.ravel().tolist()))
        T = []
        for a in range(nu):
            for b in range(nv):
                p = k + a * (nv + 1) + b
                T += [(p, p + 1, p + nv + 2), (p, p + nv + 2, p + nv + 1)]
        P = np.asarray(part.positions)[list(T[0])]
        if np.cross(P[1] - P[0], P[2] - P[0])[2] < 0:
            T = [t_[::-1] for t_ in T]
        part.indices = list(part.indices) + T
        bays.append((float(c[0]), float(c[1]), float(np.median(h)), float(d[0]), float(d[1])))
    log(f"Petrol stations: {len(bays)} marked refuelling bays at {len(pumps) // 2} pump islands")
    return mesh, bays


def texture():
    """RGBA 256 x 576: a green sheet, a bold frame with rounded corners, a white pump."""
    from PIL import Image, ImageDraw
    img = Image.new("RGBA", (512, 1152), (30, 200, 90, 0))
    d = ImageDraw.Draw(img)
    green, white = (40, 230, 110, 245), (245, 255, 248, 245)
    d.rounded_rectangle([6, 6, 505, 1145], 70, fill=(30, 200, 90, 95), outline=green, width=34)
    d.rounded_rectangle([150, 420, 310, 700], 20, fill=white)                 # pump: body, window, foot, hose
    d.rectangle([180, 455, 280, 535], fill=(20, 120, 60, 235))
    d.rectangle([130, 700, 330, 728], fill=white)
    d.line([(310, 590), (352, 590), (352, 672), (392, 672), (392, 500), (346, 452)], fill=white, width=20, joint="curve")
    return img.resize((256, 576), Image.LANCZOS)
