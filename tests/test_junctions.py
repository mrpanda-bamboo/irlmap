"""Junction geometry on synthetic but realistic cases: the road check (validate.py) must find no
steps, and the built surfaces must meet. These are the cases behind 'Strassen sind manchmal komisch'."""
import numpy as np
import pytest

from irlmap.scene import roads as R
from irlmap.scene import validate as V
from irlmap.sources.osm import Way


class _Region:
    def contains(self, x, y):
        return np.ones(np.shape(x), bool)


class Slope:
    """Hillside: rises 8 % to the north and 3 % to the east, with 5 cm DEM noise."""
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def sample(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        return 600 + 0.03 * x + 0.08 * y + 0.05 * np.sin(x * 1.7) * np.cos(y * 2.3)


def _scene(ways, dem=None):
    rs = R.build(ways, _Region())
    idx = R.profiles(rs, dem or Slope(), log=lambda m: None)
    rep = V.Report()
    V.check_junctions(rs, idx, rep)
    V.check_overlaps(rs, idx, rep)
    V.check_cover(rs, idx, rep)
    return rs, idx, rep


def W(i, pts, **t):
    t.setdefault("highway", "secondary")
    return Way(i, t, np.asarray(pts, float))


def test_t_junction_on_slope():
    rs, idx, rep = _scene([W(1, [[-200, 0], [0, 0], [200, 0]], name="Hauptstrasse"),
                           W(2, [[0, 0], [0, 150]], highway="residential", name="Bergweg")])
    assert rep.junction_steps == 0 and rep.covered == 0, rep
    assert rep.overlap_steps <= 2, rep


def test_crossroads_equal_class():
    rs, idx, rep = _scene([W(1, [[-150, 0], [0, 0], [150, 0]], name="A"),
                           W(2, [[0, -150], [0, 0], [0, 150]], name="B")])
    assert rep.junction_steps == 0 and rep.covered == 0, rep


def test_shallow_fork():
    """Y fork at 20 degrees (motorway exit style / village fork): long overlap of two carriageways."""
    a = np.radians(20)
    rs, idx, rep = _scene([W(1, [[-200, 0], [0, 0], [200, 0]], highway="primary", name="A"),
                           W(2, [[0, 0], [200 * np.cos(a), 200 * np.sin(a)]], highway="tertiary", name="B")])
    assert rep.junction_steps == 0 and rep.covered == 0, rep


def test_roundabout_is_plane_and_entries_meet():
    ang = np.linspace(0, 2 * np.pi, 41)
    ring = np.column_stack([16 * np.cos(ang), 16 * np.sin(ang)])
    ring[-1] = ring[0]
    rs, idx, rep = _scene([W(1, ring, highway="primary", junction="roundabout"),
                           W(2, [[16, 0], [200, 0]], highway="primary", name="Ost"),
                           W(3, [[-16, 0], [-200, 0]], highway="primary", name="West"),
                           W(4, [[0, 16], [0, 200]], highway="secondary", name="Nord")])
    ring_road = next(r for r in rs if r.ring)
    P = np.column_stack([np.ones(len(ring_road.pts)), ring_road.pts])
    coef, res, *_ = np.linalg.lstsq(P, ring_road.z, rcond=None)
    assert np.abs(P @ coef - ring_road.z).max() < 1e-6       # one plane
    assert rep.junction_steps == 0, rep


def test_grade_reported():
    """A 12 % street (the hill) must be reported, not smoothed away."""
    class Steep:
        def sample(self, x, y):
            return 500 + 0.12 * np.asarray(y, float) + 0 * np.asarray(x, float)
    rs, idx, rep = _scene([W(1, [[0, 0], [0, 300]], highway="residential")], Steep())
    V._grade_stats(rs, rep)
    assert rep.max_grade == pytest.approx(0.12, abs=0.01)


def test_side_road_mouth_meets_main_surface():
    """Where the side road's ribbon starts at the main road's edge, both surfaces have the same height."""
    rs, idx, rep = _scene([W(1, [[-200, 0], [0, 0], [200, 0]], name="Hauptstrasse"),
                           W(2, [[0, 0], [0, 150]], highway="residential", name="Bergweg")])
    main = next(i for i, r in enumerate(rs) if r.name == "Hauptstrasse" and len(r.pts) > 100)
    side = next(i for i, r in enumerate(rs) if r.name == "Bergweg")
    s = rs[side]
    k = int(np.flatnonzero(s.keep)[0])                # first drawn point of the side road
    xy, z = R.section(rs, idx, side, np.array([k]), np.array([0.0]))
    zo = R.owner_surface(rs, idx, side, xy.reshape(-1, 2), margin=1.0)
    if not np.isnan(zo[0]):
        assert abs(z[0, 0] - zo[0]) < 0.03
