import numpy as np
import pytest
from irlmap import native
from irlmap.scene import smooth
from irlmap.export import ailine


def _strip(z, w=6.0, ds=0.5):
    x = np.arange(len(z)) * ds
    P = np.array([[[x[i], s * w / 2, z[i]] for s in (-1, 1)] for i in range(len(z))])
    T = []
    for i in range(len(z) - 1):
        a, b, c, d = P[i, 0], P[i + 1, 0], P[i + 1, 1], P[i, 1]
        T += [[a, b, c], [a, c, d]]
    return np.array(T), x


@pytest.mark.skipif(native.lib is None, reason="needs the native library")
def test_a_kink_is_eased_and_everything_beside_follows():
    z = np.where(np.arange(240) * 0.5 < 60, 0.0, (np.arange(240) * 0.5 - 60) * 0.1)      # flat, then 10 %
    T, x = _strip(z)
    p, v = np.column_stack([x, 0 * x, z]), np.full(len(x), 20.0)
    S = smooth.plan(T, [(p, v)], log=lambda *_: None)
    q = S.apply(T.reshape(-1, 3)).reshape(-1, 3)
    prof = np.interp(np.arange(0, 119, smooth.DS), T.reshape(-1, 3)[np.argsort(q[:, 0], kind="stable"), 0], np.sort(q[:, 2]))
    assert np.abs(smooth._throw(z.repeat(2)[:470], np.full(470, 20.0))).max() > 0.6
    assert np.abs(smooth._throw(prof, np.full(len(prof), 20.0)))[10:-10].max() < 0.6      # (the strip ends there)
    a, b = S.apply([[60.0, 1.0, 0.0]])[0, 2], S.apply([[60.0, 1.0, 0.1]])[0, 2]
    assert b - a == pytest.approx(0.1, abs=1e-6)                         # kerb and road move together
    assert S.apply([[60.0, 9.0, 0.0]])[0, 2] == 0.0                      # far beside: untouched
    assert S.apply([[60.0, 0.0, -5.0]])[0, 2] == -5.0                    # another level: untouched


def test_a_smooth_road_stays():
    z = np.sin(np.arange(400) * 0.01) * 2
    assert np.allclose(smooth.ease(z, np.full(400, 15.0)), z)


def test_details_and_leaves_low_over_a_line():
    line = [(np.column_stack([np.arange(50.0), np.zeros(50), np.zeros(50)]), np.full(50, 10.0))]
    q = smooth.lift_leaves([[10, 0.5, 3.0], [10, 5.0, 3.0], [10, 0.5, 6.0]], line)
    assert q[:, 2].tolist() == [4.6, 3.0, 6.0]


def test_a_lane_keeps_off_the_end_of_its_level():
    mv = ailine._off_cuts(np.full(60, 5.0), np.r_[np.full(30, 3.0), np.full(30, 0.2)])
    assert abs(mv[0]) < 1e-9 and mv[-1] == pytest.approx(ailine.CAR_EDGE - 0.2)


def test_ground_in_a_driven_line_goes_under_the_road():
    line = [(np.column_stack([np.arange(50.0), np.zeros(50), np.zeros(50)]), np.full(50, 10.0))]
    P = [[10, 0.5, 0.3], [11, 3.0, 0.4], [12, 0.8, 0.2], [10, 6.0, 0.3], [11, 9.0, 0.4], [12, 7.0, 0.2]]
    Q, n = smooth.clear_ground(P, [[0, 1, 2], [3, 4, 5]], line)
    assert n == 1 and (Q[:3, 2] < 0).all() and np.allclose(Q[3:], P[3:])


def test_water_never_stands_over_a_street():
    from types import SimpleNamespace as NS
    from irlmap.scene import water
    part = NS(positions=[(10, 3, 1.4), (12, 3, 1.4), (11, 5, 1.4), (10, 30, 1.4), (12, 30, 1.4), (11, 32, 1.4),
                         (30, 3, -1.0), (32, 3, -1.0), (31, 5, -1.0)], indices=[(0, 1, 2), (3, 4, 5), (6, 7, 8)])
    r = NS(pts=np.column_stack([np.arange(50.0), np.zeros(50)]), z=np.zeros(50), hw=3.0, bridge=False, tunnel=False, keep=None)
    assert water.off_roads(NS(parts={"irl_water": part}), [r]) == 1
    assert part.indices == [(3, 4, 5), (6, 7, 8)]


def test_tube_wall_opens_where_another_tube_forks_off():
    from types import SimpleNamespace as NS

    from irlmap.scene import tunnels as T

    x = np.arange(0, 61.0)
    n = len(x)
    main = NS(pts=np.column_stack([x, 0 * x]), z=np.zeros(n), hw=3.0)
    side = NS(pts=np.column_stack([x, 0.15 * x]), z=np.zeros(n), hw=2.5)
    outline = {0: [T._section(3.9)] * n, 1: [T._section(3.4)] * n}
    inside = T._inside_others([main, side], [0, 1], 0, outline)
    # the main tube's wall at x = 26 stands on the side tube's axis; at x = 26 on the far side it is its own
    assert inside([(26.0, 3.9, 1.0)])[0] and not inside([(26.0, -3.9, 1.0)])[0]
    assert not inside([(26.0, 3.9, 6.5)])[0] and not inside([(80.0, 12.0, 1.0)])[0]
