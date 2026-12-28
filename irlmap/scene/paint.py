"""Paint lies flat on the ground. The last word on every painted line, on the finished meshes: a triangle that
climbs from one level to another (the parking bays under a bridge stood upright up to its deck), or that hangs in
the air, is taken out. The same measure (faults) is what the offline checks use on a finished track."""

from __future__ import annotations

import numpy as np

from .. import native

PAINT = ("rs_paint", "fs_bay")       # materials (prefix)
STEEP = 0.40                # grade: no road or square is that steep
RISE = 0.04                 # m: ... over at least this height (slivers of 2 cm are no fault)
HANG = 0.12                 # m between the paint and the surface under it


def faults(P, solid=None):
    """(steep, hanging) masks of the paint triangles P (n, 3, 3). solid: a native.Bvh of everything paint may
    lie on, or None."""
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    grade = np.hypot(n[:, 0], n[:, 1]) / np.maximum(np.abs(n[:, 2]), 1e-9)
    steep = (grade > STEEP) & (np.ptp(P[:, :, 2], axis=1) > RISE)
    hang = np.zeros(len(P), bool)
    if solid is not None and len(P):
        c = P.mean(axis=1) + (0.0, 0.0, 0.03)
        t, i, _ = solid.cast(c, np.array([0.0, 0.0, -1.0]), 60.0)
        hang = (i < 0) | (t > HANG + 0.03)
    return steep, hang


def clean(meshes, ground, log=print):
    """Takes the faulty paint out of the meshes; ground: triangle array of all surfaces. Returns
    (triangles taken out, left: must be 0)."""
    solid = native.Bvh(ground) if native.lib is not None and len(ground) else None
    cut, left, spots = 0, 0, []
    for mesh in meshes:
        for mat, part in mesh.parts.items():
            if not mat.startswith(PAINT) or not len(part.indices):
                continue
            I = np.asarray(part.indices, int).reshape(-1, 3)
            P = np.asarray(part.positions, float)[I]
            steep, hang = faults(P, solid)
            bad = steep | hang
            if not bad.any():
                continue
            cut += int(bad.sum())
            spots += np.round(P[bad].mean(axis=1), 1).tolist()
            part.indices = [tuple(int(v) for v in t) for t in I[~bad]]
            left += int(sum(m.sum() for m in faults(P[~bad], solid)))
    if cut:
        log(f"Paint: {cut} triangles that did not lie on the ground taken out (first at {spots[0]})")
    return cut, left
