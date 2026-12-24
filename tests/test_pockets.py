"""Ground showing through the asphalt (scene/pockets.py)."""
import numpy as np
import pytest

from irlmap import native
from irlmap.scene import pockets

pytestmark = pytest.mark.skipif(native.lib is None, reason="needs the native library")


def sheet(x0, x1, y0, y1, z):
    a, b, c, d = (x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)
    return [[a, b, c], [a, c, d]]


def road_with_hole(x0, x1, y0, y1):
    return np.array(sheet(20, x0, 20, 60, 1.0) + sheet(x1, 100, 20, 60, 1.0) + sheet(x0, x1, 20, y0, 1.0)
                    + sheet(x0, x1, y1, 60, 1.0))


GROUND = np.array(sheet(-20, 150, -20, 150, 0.9))


def test_label():
    m = np.array([[1, 0, 1, 1], [1, 0, 0, 1], [1, 1, 0, 0], [0, 0, 0, 1]], bool)
    lab, n = pockets.label(m)
    assert n == 3 and lab[0, 0] == lab[2, 1] and lab[0, 2] == lab[1, 3] != lab[0, 0] and lab[3, 3] not in (lab[0, 0], lab[0, 2])


def test_label_of_a_u_shape():
    m = np.array([[1, 0, 1], [1, 0, 1], [1, 1, 1]], bool)
    assert pockets.label(m)[1] == 1


def test_small_hole_is_closed_flush_and_a_lawn_stays():
    T, n, m2 = pockets.fill([(0, 0)], road_with_hole(50, 53, 40, 42), GROUND, np.zeros((0, 3, 3)))
    assert n == 1 and abs(m2 - 6) < 1.5
    t, i, _ = native.Bvh(T).cast([[51.5, 41, 5.0]], (0, 0, -1), 10)
    assert i[0] >= 0 and abs(5 - t[0] - 1.0) < 0.02
    assert pockets.fill([(0, 0)], road_with_hole(50, 60, 35, 45), GROUND, np.zeros((0, 3, 3)))[1] == 0


def test_a_planted_bed_with_a_kerb_stays():
    kerb = np.array(sheet(49.8, 50.2, 40, 42, 1.1))
    assert pockets.fill([(0, 0)], road_with_hole(50, 53, 40, 42), GROUND, kerb)[1] == 0
