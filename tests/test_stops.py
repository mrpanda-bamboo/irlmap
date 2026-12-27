"""Tram stops, masts, wires and mapped walls beside the tracks."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from irlmap import native
from irlmap.mesh import Mesh
from irlmap.scene import barriers, overhead, railinfra as RI, signage, stops

needs_native = pytest.mark.skipif(native.lib is None, reason="no native library")


class _NoRoads:
    def near(self, *a):
        return ()


def _slab(x0, x1, y0, y1, z):
    return np.array([[(x0, y0, z), (x1, y0, z), (x1, y1, z)], [(x0, y0, z), (x1, y1, z), (x0, y1, z)]], float)


def _track(y, x0=0, x1=200, z=0.0, tram=True):
    T = RI._Track()
    x = np.arange(x0, x1 + 1, 2.0)
    T.id, T.tags, T.tram, T.wire = int(y * 10), {}, tram, True
    T.pts = np.column_stack([x, np.full(len(x), float(y))])
    T.dir = np.tile([1.0, 0.0], (len(x), 1))
    T.left = np.tile([0.0, 1.0], (len(x), 1))
    T.z, T.rail, T.good = np.full(len(x), z), np.ones(len(x), bool), np.ones(len(x), bool)
    return T


def _stop(tracks, at, drive=(), rings=(), ground=lambda x, y: 0.0, z=0.0, roofs=()):
    signage._POLES.clear()
    grid = RI._Grid(16.0)
    for T in tracks:
        for i in range(len(T.pts)):
            grid.add(T.pts[i], (T.pts[i], T.dir[i], T.z[i], True, T.tram))
    space = overhead.Space(list(drive) or [_slab(-900, -890, 0, 1, 0)], [])
    node = [(1, {"railway": "tram_stop"}, np.array(at, float))]
    return stops.build(node, tracks, grid, space, ground, RI._Houses(rings), log=lambda *a: None, roofs=roofs)


def _pos(m, mat):
    return np.asarray(m.parts[mat].positions, float)


@needs_native
def test_platform_beside_the_track_on_the_outer_side():
    kit, signs = _stop([_track(0), _track(3)], (100, 0))
    top = _pos(kit, "sw_walk")
    assert np.ptp(top[:, 0]) >= 20
    low = top[top[:, 1] < 0]
    assert len(low) and low[:, 1].max() < -stops.EDGE + 0.01          # clear of the tram
    assert top[top[:, 1] > 0, 1].min() > 3 + stops.EDGE - 0.01        # the other track has its own on its outer side
    assert top[:, 2].max() == pytest.approx(stops.RISE, abs=0.02)
    assert "bw_glass" in kit.parts and "rs_sign" in signs.parts
    # it stands on the ground all round
    assert _pos(kit, "sw_curb")[:, 2].min() < -0.1


@needs_native
def test_platform_lies_under_the_surveyed_roof():
    roof = [(112, 1.8), (126, 1.8), (126, 4.6), (112, 4.6)]
    kit, _ = _stop([_track(0)], (100, 0), roofs=[roof])
    top = _pos(kit, "sw_walk")
    assert top[:, 1].min() > 0 and top[:, 0].min() < 112 and top[:, 0].max() > 126
    assert "bw_glass" not in kit.parts                                # (no second roof)


@needs_native
def test_stop_behind_a_traffic_lane_is_on_the_footway():
    kit, signs = _stop([_track(0)], (100, 0), drive=[_slab(-50, 250, -5, 5, 0.0)])
    assert "sw_walk" not in kit.parts
    assert np.abs(_pos(kit, "bw_glass")[:, 1]).min() > 5.0
    assert np.abs(_pos(signs, "rs_sign")[:, 1]).min() > 5.0


@needs_native
def test_stop_on_a_bridge_stands_on_the_bridge():
    deck = _slab(-50, 250, -3.0, 3.0, 8.0)
    kit, signs = _stop([_track(0, z=8.0)], (100, 0), drive=[deck])
    assert all(np.asarray(p.positions)[:, 2].min() > 7 for p in [*kit.parts.values(), *signs.parts.values()])


@needs_native
def test_no_stop_in_a_house():
    house = np.array([(0, 1), (200, 1), (200, 30), (0, 30)], float)
    kit, _ = _stop([_track(0)], (100, 0), rings=[house])
    assert _pos(kit, "sw_walk")[:, 1].max() < 0


@needs_native
def test_wire_stays_under_a_low_bridge_and_comes_down_gently():
    T = _track(0)
    signage.SPACE = overhead.Space([_slab(90, 110, -20, 20, 5.0)], [])
    try:
        m = Mesh()
        RI._wires(m, [T], RI._Supports(), RI._Supports(), [], _NoRoads())
    finally:
        signage.SPACE = None
    p = _pos(m, "cat_wire")
    under = p[(p[:, 0] > 90) & (p[:, 0] < 110)]
    assert len(under) and under[:, 2].max() < 5.0
    assert p[(p[:, 0] < 40), 2].max() == pytest.approx(RI.CONTACT, abs=0.05)


def test_walls_only_where_they_have_a_reason():
    p = np.column_stack([np.arange(0, 40, 2.0), np.zeros(20)])
    z = np.zeros(20)
    every = lambda x, y: np.ones(len(np.atleast_1d(x)), bool)
    assert not barriers._with_reason(p, z, "wall", lambda x, y: 0.0, every)
    assert not barriers._with_reason(p, z, "retaining_wall", lambda x, y: 0.0, None)
    assert barriers._with_reason(p, z, "wall", lambda x, y: 0.0, None)
    step = lambda x, y: 1.0 if y > 0 and x < 21 else 0.0
    got = barriers._with_reason(p, z, "retaining_wall", step, None)
    assert len(got) == 1 and got[0][0][:, 0].max() <= 22

    class Even:              # the terrain has a step, the square built over it has none
        def height(self, q, near=None):
            return np.zeros(len(q))
    assert not barriers._with_reason(p, z, "wall", step, every, paving=Even())


def test_wall_ends_before_the_rails():
    p = np.column_stack([np.zeros(21), np.arange(-20, 21, 2.0)])
    rails = np.column_stack([np.arange(-30, 30, 1.0), np.zeros(60)])
    got = barriers._off_rails(p, np.zeros(21), rails)
    assert len(got) == 2 and all(np.abs(q[:, 1]).min() > 2.2 for q, _ in got)


def test_zebra_goes_on_over_the_tracks(monkeypatch):
    bars = []
    monkeypatch.setattr(signage, "_paint_quad", lambda m, mat, r, i, q, **k: bars.append(np.array(q)))
    d = np.array([1.0, 0.0])
    done = [(np.array([0.0, 8.0]), d, 2.5, 3.0, 0.0)]
    signage._join_zebras(Mesh(), [], None, done, (np.array([0.0, 0.0]), d, 2.5, 3.0, 0.0))
    y = np.array(bars)[:, :, 1]
    assert len(bars) >= 2 and y.min() >= 2.9 and y.max() <= 5.2
