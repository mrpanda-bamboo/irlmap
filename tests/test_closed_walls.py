"""Surveyed walls: feet, gaps up to the roof, holes between pieces."""
import numpy as np

from irlmap.scene import closed

GABLE = [np.array(t, float) for t in (
    [(0, 0, 0), (3, 0, 0), (3, 0, 5)], [(0, 0, 0), (3, 0, 5), (0, 0, 3)],
    [(3, 0, 0), (6, 0, 0), (3, 0, 5)], [(6, 0, 0), (6, 0, 3), (3, 0, 5)])]
SPLIT = [np.array(t, float) for t in ([(0, 0, 0), (6, 0, 0), (3, 0, 5)], [(0, 0, 0), (3, 0, 5), (0, 0, 3)],
                                     [(6, 0, 0), (6, 0, 3), (3, 0, 5)])]
ROOF = [np.array(t, float) for t in ([(0, 0, 3), (3, 0, 5), (3, 8, 5), (0, 8, 3)], [(3, 0, 5), (6, 0, 3), (6, 8, 3), (3, 8, 5)])]


def test_ridge_point_is_no_foot():
    f = closed.feet(SPLIT)
    assert (60, 0) not in f and f[(0, 0)] == 0 and f[(120, 0)] == 0


def test_closed_gable_needs_nothing():
    assert closed.gaps(GABLE, ROOF) == [] and closed.gaps(SPLIT, ROOF) == []


def test_low_wall_is_closed_up_to_the_roof():
    low = [np.array([(0, 0, 0), (6, 0, 0), (6, 0, 2.5), (0, 0, 2.5)], float)]
    g = closed.gaps(low, ROOF)
    a = sum(closed.area(q) for q, _ in g)
    assert abs(a - (6 * 0.5 + 6 * 2 / 2)) < 0.3


def test_garden_wall_ends_at_a_retaining_wall():
    from irlmap.scene import barriers
    p = np.column_stack([np.arange(0, 20.0), np.zeros(20)])
    wall = np.array([[(10, 0.3, 0), (30, 0.3, 0), (30, 0.3, 3)], [(10, 0.3, 0), (30, 0.3, 3), (10, 0.3, 3)]], float)
    out = barriers._beside_walls(p, np.zeros(20), wall)
    assert len(out) == 1 and out[0][0][:, 0].max() <= 9 and len(out[0][0]) >= 8
    assert len(barriers._beside_walls(p, np.zeros(20), wall + [0, 50, 0])[0][0]) == 20
