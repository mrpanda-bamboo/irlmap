"""Which triangles stand around a place of a finished track (fast): py tools/mesh_at.py <track> x,y[,r[,z0,z1]] [name filter]
One line per mesh: triangles, height range, extent."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from trackray import Track  # noqa: E402
T = Track(sys.argv[1])
v = [float(a) for a in sys.argv[2].split(",")] + [None] * 4
r = v[2] or 3.0
q = T.pos[T.idx]
lo, hi = q.min(axis=1), q.max(axis=1)
k = (lo[:, 0] < v[0] + r) & (hi[:, 0] > v[0] - r) & (lo[:, 1] < v[1] + r) & (hi[:, 1] > v[1] - r)
if v[3] is not None:
    k &= (hi[:, 2] > v[3]) & (lo[:, 2] < v[4])
for m in np.unique(T.of[k]):
    if len(sys.argv) > 3 and sys.argv[3] not in T.mesh[m][0]:
        continue
    j = k & (T.of == m)
    print(f"{T.mesh[m][0]:44s} {j.sum():5d} tris  z {lo[j, 2].min():8.2f} .. {hi[j, 2].max():8.2f}   steepest rise {np.max(hi[j, 2] - lo[j, 2]):.2f}")
