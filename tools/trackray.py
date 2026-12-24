"""A finished track in memory for ray casting on the CPU (native/src/trace.rs), without the game.

Track(id_or_folder): all nearest-LOD meshes; .cast(org, dir, tmax, want, any) -> (distance, triangle id, uv).
Coordinates: track local frame (x east, y north, z up) as every build log prints them.
Used by tools/track_sim.py (virtual drive) and tools/render.py (pictures)."""

from __future__ import annotations

import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from irlmap import native  # noqa: E402
from irlmap.export import kn5  # noqa: E402

TRACKS = Path(r"C:\Program Files (x86)\Steam\steamapps\common\assettocorsa\content\tracks")
DRIVE, WALL, SEEN, ROAD = 1, 2, 4, 8       # triangle flags: drivable, collision wall, visible, road or paving
Bvh = native.Bvh
if native.lib is None:
    raise SystemExit("irlmap_native.dll missing or too old: run build-native.bat")


def flags_of(name: str) -> int:
    if name.startswith(("1ROAD", "1GRAVEL")):
        return DRIVE | SEEN | ROAD
    if name.startswith("1GROUND"):
        return DRIVE | SEEN
    return WALL | SEEN if name.startswith("1") else SEEN


class Track:
    def __init__(self, track, textures=False):
        if str(track).startswith("sec:"):                 # a piece built by tools/section.py
            track = Path(tempfile.gettempdir()) / "irlmap_section" / track[4:]
        self.dir = Path(track) if Path(track).is_dir() else TRACKS / track
        files = sorted(self.dir.glob("*.kn5"))
        with ThreadPoolExecutor(4) as pool:
            parts = list(pool.map(lambda f: kn5.read(str(f), textures), files))
        self.mesh, self.mats, self.tex = [], [], []      # (name, file, material index); materials; textures per file
        V, I, F, M = [], [], [], []
        nv = 0
        for k, (_, tex, mats, root) in enumerate(parts):
            m0 = len(self.mats)
            self.mats += [(m, k) for m in mats]
            self.tex.append(tex)
            for nd, _ in kn5.walk(root):
                if nd.cls != 2 or nd.verts is None or not len(nd.indices) or nd.lod_in > 0:
                    continue
                q = np.asarray(nd.indices, np.int64).reshape(-1, 3) + nv
                V.append(nd.verts)
                I.append(q.astype(np.int32))
                fl = flags_of(nd.name)
                F.append(np.full(len(q), fl if nd.renderable and nd.visible else fl & ~SEEN, np.uint8))
                M.append(np.full(len(q), len(self.mesh), np.int32))
                self.mesh.append((nd.name, files[k].name, m0 + nd.material))
                nv += len(nd.verts)
        v = np.concatenate(V)
        p, n = v["pos"], v["nrm"]
        self.pos = np.column_stack([p[:, 0], -p[:, 2], p[:, 1]])
        self.nrm = np.column_stack([n[:, 0], -n[:, 2], n[:, 1]])
        self.uv = np.array(v["uv"])
        self.idx, self.flag, self.of = np.concatenate(I), np.concatenate(F), np.concatenate(M)
        self.bvh = Bvh(self.pos[self.idx], self.flag)
        self.cast = self.bvh.cast

    def name(self, tri):
        return self.mesh[self.of[tri]][0] if tri >= 0 else "-"

    def down(self, P, above=1.0, reach=6.0, want=DRIVE):
        """Height of the surface under points (x, y, z), looking down from z + above (nan: none), triangle."""
        P = np.asarray(P, float).reshape(-1, 3)
        t, i, _ = self.cast(P + [0, 0, above], (0, 0, -1), above + reach, want)
        return np.where(i >= 0, P[:, 2] + above - t, np.nan), i
