"""Steps between two carriageways (tools/look_check.py) and streets that meet themselves (roads._split_loops)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from irlmap.scene import roads as R
from irlmap.sources.osm import Way

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import look_check as L  # noqa: E402


class Ground:
    """A stand-in for a finished track: one carriageway mesh with the height z(x, y)."""
    def __init__(self, z):
        self.z = z
        self.mesh = [("1ROAD_1_0_0",)]
        self.of = np.zeros(1, int)
        self.flag = np.array([L.ROAD])
        self.pos = np.array([[-20.0, -20, 0], [20, -20, 0], [20, 20, 0]])
        self.idx = np.array([[0, 1, 2]])

    def cast(self, o, d, reach, want):
        o = np.atleast_2d(o)
        if np.ndim(d) > 1:                       # sideways, looking for a wall: there is none
            return np.full(len(o), np.inf), np.full(len(o), -1), None
        inside = (np.abs(o[:, 0]) <= 20) & (np.abs(o[:, 1]) <= 20)
        return o[:, 2] - self.z(o[:, 0], o[:, 1]), np.where(inside, 0, -1), None


def test_even_slope_is_no_step():
    assert not len(L.lane_steps(Ground(lambda x, y: 0.40 * x)))


def test_half_a_metre_between_two_lanes_is_a_step():
    assert len(L.lane_steps(Ground(lambda x, y: np.where(x > 0.13, 0.5, 0.0) + 0.05 * y)))


def _way(pts, **tags):
    return Way(7, {"highway": "residential", **tags}, np.asarray(pts, float))


LOLLIPOP = [(0, 0), (20, 0), (40, 0), (60, 0), (60, 30), (40, 30), (20, 0)]


def test_street_meeting_itself_is_cut():
    out = R._split_loops([_way(LOLLIPOP)])
    assert len(out) == 3 and {w.id for w in out} == {7}
    assert np.allclose(np.vstack([out[0].pts] + [w.pts[1:] for w in out[1:]]), LOLLIPOP)
    for w in out:
        assert len(w.pts) >= 2 and not np.allclose(w.pts[0], w.pts[-1])


def test_the_same_when_it_starts_in_its_middle():
    assert len(R._split_loops([_way(LOLLIPOP[::-1])])) == 3


def test_plain_streets_and_rings_stay():
    line, ring = _way([(0, 0), (20, 0), (40, 5), (60, 9), (80, 9)]), _way(LOLLIPOP[1:])
    round_ = _way(LOLLIPOP, junction="roundabout")
    assert R._split_loops([line, ring, round_]) == [line, ring, round_]
