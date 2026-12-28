"""Walls between levels have no gap, carriageways stay flat up to them, short links lie on both streets."""
import numpy as np

from irlmap.scene import railinfra
from irlmap.scene import roads as R
from test_roundA_levels import Flat, W, _Region, _two_levels


def test_the_upper_road_closes_a_gap_in_the_wall():
    rs, _, lo, _ = _two_levels()
    R.level_cuts(rs, log=lambda m: None)
    mid = len(rs[lo].pts) // 2
    rs[lo].cut_other[mid - 5:mid + 6] = -1               # the lower road notes no neighbour for 10 m
    lines = R._level_lines(rs)
    x = np.sort(np.concatenate([q[:, 0] for q, *_ in lines]))
    x = x[np.abs(x) < 100]
    assert np.diff(x).max() < 2.5
    assert all(np.all(top > low) for _, _, low, top, _ in lines)


def test_carriageway_keeps_its_height_up_to_the_wall():
    """A third, more important street (not the one noted for the wall) reaches under the edge."""
    rs, idx, lo, hi = _two_levels()
    R.level_cuts(rs, log=lambda m: None)
    r = rs[lo]
    mid = len(r.pts) // 2
    r.cut_other[:] = np.where(r.cut_other >= 0, 99, -1)      # (the wall is noted for some other street)
    sel = np.arange(mid - 3, mid + 4)
    _, z = R.section(rs, idx, lo, sel, np.linspace(-1, 1, 9))
    assert np.abs(np.diff(z, axis=1)).max() < 0.06


def test_short_link_lies_on_both_streets():
    rs = R.build([W(1, [[-100, 0], [100, 0]], name="Unten"), W(2, [[-100, 24], [100, 24]], name="Oben"),
                  W(3, [[0, 0], [0, 24]], highway="residential", name="Stich")], _Region())
    idx = R.profiles(rs, Flat(), log=lambda m: None)
    a, b, c = (next(k for k, r in enumerate(rs) if r.name == n) for n in ("Unten", "Oben", "Stich"))
    rs[b].z = rs[b].z + 2.0
    r = rs[c]
    up = r.pts[0, 1] < r.pts[-1, 1]
    r.z = 500.0 + 2.0 * np.linspace(0, 1, len(r.pts))[::1 if up else -1]
    assert R.lay_links(rs, idx) == 1
    own = R.owner_surface(rs, idx, c, r.pts, dip=False)
    on = np.isfinite(own)
    assert np.abs(own - r.z)[on].max() < 0.01 and np.abs(np.diff(r.z)).max() < 0.25
    assert R.lay_links(rs, idx) == 0


def test_two_lanes_of_a_yard_ramp_are_one_surface():
    rs = R.build([W(1, [[0, 0], [60, 0]], highway="service"), W(2, [[0, 0], [60, 5]], highway="service"),
                  W(3, [[0, 40], [60, 40]], highway="service")], _Region())
    at = {int(round(r.pts[-1, 1] + r.pts[0, 1])): r for r in rs}
    assert R._one_ramp(at[0], at[5]) and not R._one_ramp(at[0], at[80])


def test_no_mast_in_a_lane():
    rs = R.build([W(1, [[-100, 0], [100, 0]], width="7")], _Region())
    R.profiles(rs, Flat(), log=lambda m: None)
    assert railinfra._in_lane(rs, np.array([10.0, 2.0]), 500.0)
    assert not railinfra._in_lane(rs, np.array([10.0, 6.0]), 500.0)
    assert not railinfra._in_lane(rs, np.array([10.0, 2.0]), 507.0)
