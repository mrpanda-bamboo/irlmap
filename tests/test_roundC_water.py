"""Round C: rivers and lakes as a water surface with a bed cut into the ground."""
import numpy as np

from irlmap.scene import water as W
from irlmap.sources.osm import Area


class Region:
    tiles = {(i, j) for i in range(-1, 1) for j in range(-1, 1)}


class Dem:
    def sample(self, x, y):
        return 400.0 + 0.01 * np.asarray(x, float)        # a river falling to the west


def river():
    ring = np.array([[-100.0, -10], [100, -10], [100, 10], [-100, 10]])
    return Area(1, {"natural": "water", "water": "river"}, [ring], [])


def test_level_follows_the_river_and_bed_is_lowered():
    w = W.Water([river()], Region(), Dem(), log=lambda *a: None)
    assert w.ok
    x = np.array([-50.0, 50.0, 0.0])
    y = np.array([0.0, 0.0, 30.0])
    z = Dem().sample(x, y)
    low = w.lower(x, y, z)
    assert low[0] < z[0] - 1.0 and low[1] < z[1] - 1.0        # in the middle: a bed
    assert low[2] == z[2]                                     # beside the river: untouched
    m = w.mesh()
    P = np.array(m.parts["irl_water"].positions)
    assert len(P) > 100
    west, east = P[P[:, 0] < -40, 2].mean(), P[P[:, 0] > 40, 2].mean()
    assert east > west + 0.5                                  # keeps the slope
    assert abs(P[np.abs(P[:, 0]) < 2, 2].mean() - 400.0) < 0.2


def test_skips_covered_and_tiny_water():
    tiny = Area(2, {"natural": "water"}, [np.array([[0.0, 0], [3, 0], [3, 3], [0, 3]])], [])
    covered = Area(3, {"natural": "water", "covered": "yes"}, [river().outers[0]], [])
    assert W.polygons([tiny, covered]) == []


def test_bank_is_even_not_a_saw():
    """A shore at an angle to the 1 m grid: the ground crosses the water level along a line."""
    ring = np.array([[-100.0, -60], [100, 40], [100, 70], [-100, -30]])

    class Quay(Dem):                                           # 3 m high ground outside the river
        def sample(self, x, y):
            x, y = np.asarray(x, float), np.asarray(y, float)
            return super().sample(x, y) + 3.0 * ((y < x / 2 - 10) | (y > x / 2 + 20))
    w = W.Water([Area(1, {"natural": "water"}, [ring], [])], Region(), Quay(), log=lambda *a: None)
    x = np.arange(-60.0, 60.0)
    sd = -1.0                                                  # 1 m outside the lower shore
    n = np.array([100.0, 200.0]) / np.hypot(100, 200)          # along the shore: (2, 1); outward: (1, -2)
    out = np.array([n[0], -n[1]])
    p = np.column_stack([x, x / 2 - 10.0]) + out * 1.0
    got = w.shore(p[:, 0], p[:, 1])
    assert np.abs(got - sd).max() < 0.35
    high = Dem().sample(p[:, 0], p[:, 1]) + 5.0                # a 5 m quay
    z = w.lower(p[:, 0], p[:, 1], high)
    assert (z < high - 2.0).all()
    assert np.allclose(w.lower(p[:, 0], p[:, 1], high, hold=np.ones(len(x))), high)   # a road there: untouched


def test_steep_slope_of_paving_goes_as_a_whole():
    from irlmap.scene import paved

    class NoRoads:
        def near(self, *a):
            return []
    # flat for x < 10, then a 45 degree slope down (used to leave every other triangle: a checkerboard)
    polys = [[np.array(p, float) for p in ((x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1))]
             for x in range(1, 30) for y in range(1, 20)]
    pos, _, _, tris = paved._poly_arrays(polys, lambda x, y: 500.0 - max(0.0, x - 10.0), [], NoRoads(), 4.0)
    c = pos[tris].mean(axis=1)
    assert (c[:, 0] < 10).sum() > 300 and ((c[:, 0] > 14) & (c[:, 0] < 27)).sum() == 0


def test_tram_deck_does_not_sag():
    from irlmap.scene.tram import _nosag
    z = np.r_[np.full(20, 412.0), np.linspace(412, 408, 10), np.linspace(408, 411, 10), np.full(20, 411.0)]
    out = _nosag(z)
    assert out.min() > 410.5 and np.abs(np.diff(out)).max() < 0.45
    ramp = np.linspace(405.0, 412.0, 60)                       # a ramp down to the street stays
    assert np.allclose(_nosag(ramp), ramp)
