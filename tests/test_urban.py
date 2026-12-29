"""What counts as a built-up area: a village does, a few barns on a pass road do not."""

import numpy as np

from irlmap.scene import roads as R



def _houses(xs):
    return [np.array([[x, 8.0], [x + 10, 8.0], [x + 10, 18.0], [x, 18.0]]) for x in xs]


def test_village_needs_enough_houses():
    line = np.column_stack([np.arange(0, 300, 2.0), np.zeros(150)])
    def check(xs):
        rings = _houses(xs)
        c = np.array([r.mean(axis=0) for r in rings])
        return R._village(line, c, np.array([np.max(np.linalg.norm(r - q, axis=1)) for r, q in zip(rings, c)]))
    assert not check([20, 60, 200, 260])
    assert check(range(0, 300, 25))


def test_houses_far_from_the_road_do_not_count():
    line = np.column_stack([np.arange(0, 300, 2.0), np.zeros(150)])
    c = np.column_stack([np.arange(0, 300, 20.0), np.full(15, 50.0)])
    assert not R._village(line, c, np.full(15, 7.0))
