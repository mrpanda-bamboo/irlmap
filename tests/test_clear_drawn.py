"""Ground lying a little above a carriageway as built goes under it; another level stays."""
import numpy as np
import pytest
from types import SimpleNamespace
from irlmap import native
from irlmap.scene import validate


@pytest.mark.skipif(native.lib is None, reason="needs the native library")
def test_ground_goes_under_the_built_road(monkeypatch):
    monkeypatch.setattr(validate, "_join_borders", lambda tiles: None)
    x, y = np.meshgrid(np.arange(9.), np.arange(9.))
    P = np.column_stack([x.ravel(), y.ravel(), np.full(81, 0.2)])
    k = np.array([r * 9 + c for r in range(8) for c in range(8)])
    I = np.concatenate([np.column_stack([k, k + 1, k + 10]), np.column_stack([k, k + 10, k + 9])])
    road = np.array([[[2, -1, 0], [5, -1, 0], [5, 9, 0]], [[2, -1, 0], [5, 9, 0], [2, 9, 0]]], float)
    t = SimpleNamespace(positions=P.copy(), indices=I)
    assert validate.clear_drawn([t], road) > 0
    on = (P[:, 0] >= 2) & (P[:, 0] <= 5)
    assert t.positions[on, 2].max() <= -0.02
    assert np.allclose(t.positions[(P[:, 0] < 1) | (P[:, 0] > 6), 2], 0.2)
    t = SimpleNamespace(positions=P + [0, 0, 3.0], indices=I)          # a hill above a tunnel or a bank
    assert validate.clear_drawn([t], road) == 0
