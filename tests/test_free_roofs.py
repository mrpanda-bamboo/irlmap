"""Roof pieces filed under a house they do not stand on; low banks in the paving."""
from types import SimpleNamespace

import numpy as np

from irlmap.mesh import Mesh
from irlmap.scene import buildings, paved


def _rect(x0, y0, x1, y1, z):
    return np.array([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], float)


def _box(x0, y0, x1, y1, z):
    c = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return [np.array([(*a, 0), (*b, 0), (*b, z), (*a, z)], float) for a, b in zip(c, c[1:] + c[:1])]


WALLS, HOUSE = _box(0, 0, 10, 10, 8), _rect(0, 0, 10, 10, 8)
PLATFORM, DORMER = _rect(20, 0, 40, 4, 4), _rect(4, 4, 6, 6, 9)


def test_platform_roof_is_not_part_of_the_house():
    mine, free = buildings._apart([HOUSE, PLATFORM, DORMER], WALLS)
    assert [id(r) for r in free] == [id(PLATFORM)] and len(mine) == 2


def test_lid_of_a_car_park_is_dropped():
    b3 = SimpleNamespace(walls=WALLS, roofs=[HOUSE, PLATFORM])
    assert len(buildings._not_cellars(b3, [_rect(18, -2, 42, 6, 0)[:, :2]]).roofs) == 1
    assert len(buildings._not_cellars(b3, [_rect(60, -2, 80, 6, 0)[:, :2]]).roofs) == 2
    assert len(b3.roofs) == 2


def test_every_post_reaches_its_own_ground():
    m = Mesh()
    buildings._canopy_posts(m, [PLATFORM], 0.0, ground=lambda x, y: 0.1 * (np.asarray(x) - 20))
    z = np.concatenate([np.asarray(p.positions, float) for p in m.parts.values()])
    for x, y, h in z[z[:, 2] < 3]:
        assert abs(h - (0.1 * (x - 20) - 0.5)) < 0.05


def _step(h):
    a, b = [(0, 0, 0), (0.3, 0, h), (0, 1, 0)], [(0.3, 0, h), (0.3, 1, h), (0, 1, 0)]
    return np.array([a, b], float)


def test_low_bank_stays_and_cliff_goes():
    steep = np.ones(2, bool)
    assert paved._low_bank(_step(0.9), steep).all()
    assert not paved._low_bank(_step(3.0), steep).any()
