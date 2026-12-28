"""Coarse distant heights run smoothly into the detailed terrain (no spikes at its corners on cliffs)."""
import numpy as np

from irlmap.scene import farland


def test_difference_runs_out_smoothly():
    tiles = {(0, 0), (1, 0), (1, 1)}
    add = farland._seam(tiles, lambda x, y: 100.0 + 0.1 * x, lambda x, y: np.full(len(x), 60.0), 0.0)
    xs = np.arange(farland.TILE * 2, farland.TILE * 2 + 900.0, 16.0)
    z = 60.0 + add(xs, np.full(len(xs), 64.0))
    assert abs(z[0] - (100.0 + 0.1 * xs[0])) < 1.0          # meets the ground at the border
    assert np.abs(np.diff(z)).max() < 3.0                   # no jump beside it
    assert abs(z[-1] - 60.0) < 1e-6                         # and is gone far away
