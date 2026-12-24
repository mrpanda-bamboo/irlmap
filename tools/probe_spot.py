"""What is built at one spot of a finished track? Lists every mesh with triangles near a point.

For each mesh (kn5 file, mesh name, material) that has triangles whose top-down footprint comes within
RADIUS of the point: triangle count, height range and the triangle centre nearest to the point.
Used to find what stands in a carriageway or floats above / lies under a road.

usage: py tools/probe_spot.py <track folder or id> <x> <y> [radius=3] [filter substring ...]
       (x = east, y = north in the track's local frame, as the build logs and checks print them)"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from irlmap.export import kn5  # noqa: E402

TRACKS = Path(r"C:\Program Files (x86)\Steam\steamapps\common\assettocorsa\content\tracks")


def _seg_dist(p, a, b):
    d = b - a
    t = np.clip(((p - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-12), 0, 1)
    return np.hypot(*(a + d * t[:, None] - p).T)


def _cross(u, v):
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def probe(track: Path, x: float, y: float, radius: float = 3.0, filters=()):
    p = np.array([x, y])
    rows = []
    for f in sorted(track.glob("*.kn5")):
        _, _, mats, root = kn5.read(str(f))
        for nd, _ in kn5.walk(root):
            if nd.cls != 2 or nd.verts is None or not len(nd.indices):
                continue
            label = f"{nd.name}|{mats[nd.material].name}"
            if filters and not any(s in label for s in filters):
                continue
            q = np.array(nd.verts["pos"], float)
            q = np.column_stack([q[:, 0], -q[:, 2], q[:, 1]])
            t = q[np.array(nd.indices, int).reshape(-1, 3)]
            lo, hi = t[:, :, :2].min(1), t[:, :, :2].max(1)
            m = (hi[:, 0] >= x - radius) & (lo[:, 0] <= x + radius) & (hi[:, 1] >= y - radius) & (lo[:, 1] <= y + radius)
            if not m.any():
                continue
            t = t[m]
            # distance from the point to each triangle's footprint (0 inside)
            a, b, c = t[:, 0, :2], t[:, 1, :2], t[:, 2, :2]
            d = np.minimum(np.minimum(_seg_dist(p, a, b), _seg_dist(p, b, c)), _seg_dist(p, c, a))
            s1 = _cross(b - a, p - a)
            s2 = _cross(c - b, p - b)
            s3 = _cross(a - c, p - c)
            inside = ((s1 >= 0) & (s2 >= 0) & (s3 >= 0)) | ((s1 <= 0) & (s2 <= 0) & (s3 <= 0))
            d[inside] = 0
            k = d <= radius
            if not k.any():
                continue
            t = t[k]
            cen = t.mean(1)
            j = int(np.hypot(*(cen[:, :2] - p).T).argmin())
            rows.append((f.name, label, int(k.sum()), float(t[:, :, 2].min()), float(t[:, :, 2].max()),
                         tuple(np.round(cen[j], 2))))
    rows.sort(key=lambda r: r[3])
    return rows


def main(argv):
    track = Path(argv[0])
    if not track.exists():
        track = TRACKS / argv[0]
    x, y = float(argv[1]), float(argv[2])
    radius = float(argv[3]) if len(argv) > 3 else 3.0
    for r in probe(track, x, y, radius, argv[4:]):
        print(f"{r[0]:<14} {r[1]:<52} n={r[2]:<5} z {r[3]:8.2f} .. {r[4]:8.2f}  nearest {r[5]}")


if __name__ == "__main__":
    main(sys.argv[1:])
