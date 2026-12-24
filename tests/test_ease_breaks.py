"""No sudden change of grade along a street, no pointed asphalt fins at junction mouths (round C)."""
import numpy as np
import pytest

from irlmap.scene import roads as R


def street(z, hw=3.0, x0=0.0, prio=6):
    """a straight west-east road with heights z, one sample per metre"""
    from types import SimpleNamespace
    n = len(z)
    pts = np.column_stack([x0 + np.arange(n, dtype=float), np.zeros(n)])
    return SimpleNamespace(pts=pts, z=np.array(z, float), hw=hw, ring=False, chain=None, priority=prio, on_route=False)


def breaks(z):
    return np.abs(np.diff(np.diff(z))).max()


def test_step_between_two_held_heights_becomes_a_ramp():
    r = street([100.0] * 60 + [100.4] * 60)
    assert R.ease_breaks([r]) >= 1
    assert breaks(r.z) <= 0.03
    assert abs(r.z[0] - 100.0) < 1e-6 and abs(r.z[-1] - 100.4) < 1e-6
    assert np.abs(r.z - np.r_[[100.0] * 60, [100.4] * 60]).max() < 0.3


def test_single_wrong_point_is_removed_without_moving_the_rest():
    z = 100 + 0.02 * np.arange(80.0)
    bad = z.copy()
    bad[40] -= 0.5
    r = street(bad)
    R.ease_breaks([r])
    assert np.abs(r.z - z).max() < 0.05


def test_smooth_road_stays_as_it_is():
    z = 100 + 2 * np.sin(np.arange(200) / 30.0)
    r = street(z)
    assert R.ease_breaks([r]) == 0
    assert np.array_equal(r.z, z)


def test_step_at_a_joint_between_two_pieces():
    a, b = street([100.0] * 50), street([100.2] * 50, x0=49.0)
    a.chain = b.chain = [(0, False), (1, False)]
    R.ease_breaks([a, b])
    assert a.z[-1] == pytest.approx(b.z[0])
    assert breaks(np.r_[a.z, b.z[1:]]) <= 0.03


def test_no_fin_where_the_other_road_ends_beside_the_mouth():
    from types import SimpleNamespace
    side = SimpleNamespace(pts=np.column_stack([np.zeros(20), np.linspace(-22.0, -3.0, 20)]), hw=2.5, chain=None)
    side.dirs = lambda: np.tile([0.0, 1.0], (20, 1))
    through = street([0.0] * 80, x0=-40.0)
    ends_here = street([0.0] * 40, x0=0.0)
    assert R._mouth_radius([side, through], side, 19, 1, 5.0) == pytest.approx(5.0)
    assert R._mouth_radius([side, ends_here], side, 19, 1, 5.0) < 2.6
