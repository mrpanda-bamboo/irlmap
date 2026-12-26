"""Railway cuttings (scene/railways.py: cut_banks)."""
from types import SimpleNamespace

import numpy as np

from irlmap.scene import railways


def test_no_ground_over_a_track():
    x, y = np.meshgrid(np.arange(65.0), np.arange(65.0))
    P = np.column_stack([x.ravel(), y.ravel(), np.where(y.ravel() > 30, 14.0, 10.0)])
    tl = SimpleNamespace(i=0, j=0, positions=P)
    q = np.column_stack([np.full(13, 32.0), np.linspace(2, 62, 13)])
    s = q[:, 1] - 2
    h = np.full(13, 10.38)
    g = np.where(q[:, 1] > 30, 14.0, 10.0)
    way = SimpleNamespace(tags={"railway": "rail"}, pts=q)

    class Net:
        def __iter__(self):
            yield way, q, s, h, g

        def fine(self, q, s, v, step):
            t = np.arange(0, s[-1] + 0.1, step)
            return np.column_stack([np.full(len(t), 32.0), t + 2]), np.interp(t, s, v)
    assert railways.cut_banks([tl], Net(), [], log=lambda *_: None) > 100
    near = (np.abs(P[:, 0] - 32) < 2.5) & (P[:, 1] > 32) & (P[:, 1] < 60)
    assert (P[near, 2] < 10.05).all()
    assert (P[np.abs(P[:, 0] - 32) > 6, 2] == np.where(P[np.abs(P[:, 0] - 32) > 6, 1] > 30, 14.0, 10.0)).all()
    assert railways.cut_banks([tl], Net(), [], log=lambda *_: None) == 0
