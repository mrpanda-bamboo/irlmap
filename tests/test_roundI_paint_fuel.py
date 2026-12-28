"""Paint stays on the ground, lanes side by side share a height, refuelling bays, bases over water."""
import numpy as np
import pytest

from irlmap import native
from irlmap.mesh import Mesh
from irlmap.scene import closed, fuelbays, paint, signage

needs = pytest.mark.skipif(native.lib is None, reason="native library")


def sheet(x0, y0, x1, y1, z):
    a, b, c, d = (x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)
    return np.array([[a, b, c], [a, c, d]], float)


class TwoLevels:
    """Ground at 0, a deck at 6 m over x > 5."""

    def height(self, pts, near=None):
        pts = np.atleast_2d(pts)
        deck = np.where(pts[:, 0] > 5, 6.0, 0.0)
        return deck if near is None else np.where(np.abs(np.asarray(near)) < 3, 0.0, deck)


def test_line_under_a_deck_stays_on_the_ground():
    m = Mesh()
    assert signage._line(m, "rs_paint", TwoLevels(), np.array([0.0, 0.0]), np.array([10.0, 0.0]))
    z = np.array(m.parts["rs_paint"].positions)[:, 2]
    assert z.max() < 0.1


@needs
def test_upright_and_hanging_paint_is_taken_out():
    m = Mesh()
    p = m.part("rs_paint")
    p.positions = [(0, 0, .01), (1, 0, .01), (1, .1, .01), (3, 0, 0), (4, 0, 5), (4, .1, 5), (6, 0, 2), (7, 0, 2), (7, .1, 2)]
    p.normals, p.uvs = [(0, 0, 1)] * 9, [(0, 0)] * 9
    p.indices = [(0, 1, 2), (3, 4, 5), (6, 7, 8)]
    assert paint.clean([m], sheet(-10, -10, 20, 10, 0.0), lambda *a: None) == (2, 0)
    assert p.indices == [(0, 1, 2)]


@needs
def test_bays_lie_beside_the_island_and_not_in_a_wall():
    pumps = [(0.0, -1.3, 0.2), (0.0, 1.3, 0.2)]
    ground = sheet(-40, -40, 40, 40, 0.0)
    wall = np.array([[(2, -3, 0), (2, 3, 0), (2, 3, 3)], [(2, -3, 0), (2, 3, 3), (2, -3, 3)],
                     [(2, 0, 1), (2.5, 0, 1), (2, 1, 1)]], float)
    mesh, bays = fuelbays.build(pumps, ground, np.zeros((0, 3, 3)), lambda *a: None)
    assert len(bays) == 2 and abs(abs(bays[0][0]) - fuelbays.BESIDE) < 1e-6
    n = np.array(mesh.parts["fs_bay"].positions)[np.array(mesh.parts["fs_bay"].indices)]
    assert (np.cross(n[:, 1] - n[:, 0], n[:, 2] - n[:, 0])[:, 2] > 0).all()
    _, bays = fuelbays.build(pumps, ground, wall, lambda *a: None)
    assert len(bays) == 1 and bays[0][0] < 0


@needs
def test_hut_over_water_gets_a_base():
    m = Mesh()
    p = m.part("irl_wall_1")
    q = [(0, 0), (3, 0), (3, 3), (0, 3)]
    for a, b in zip(q, q[1:] + q[:1]):
        k = len(p.positions)
        p.positions += [(*a, 5.0), (*b, 5.0), (*b, 8.0), (*a, 8.0)]
        p.normals += [(1, 0, 0)] * 4
        p.uvs += [(0, 0)] * 4
        p.indices += [(k, k + 1, k + 2), (k, k + 2, k + 3)]
    n = closed.stand_in_water({0: (m, np.zeros(2))}, sheet(-50, -50, 50, 50, -2.0), sheet(-50, -50, 50, 50, 0.0), lambda *a: None)
    assert n == 1
    assert np.array(m.parts["irl_plinth"].positions)[:, 2].min() < -1.0
