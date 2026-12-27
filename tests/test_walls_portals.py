"""Paving at walls between two levels (roads.off_level_walls), railway tunnel portals, posts beyond the map."""
from types import SimpleNamespace

import numpy as np

from irlmap.mesh import Mesh
from irlmap.scene import buildings, railportals, roads


class _Road:
    """Straight road along x at y = 0, 3 m each side, cut on its left at y = 2 beside a road 1 m higher."""
    def __init__(self, z, cut):
        self.pts = np.column_stack([np.arange(21.0), np.zeros(21)])
        self.z = np.full(21, z)
        self.cut = np.column_stack([np.full(21, -np.inf), np.full(21, 2.0)]) if cut else None
        self.cut_low = np.column_stack([np.zeros(21, bool), np.ones(21, bool)])
        self.cut_other = np.column_stack([np.full(21, -1), np.ones(21, int)])

    def dirs(self):
        return np.tile([1.0, 0.0], (21, 1))

    def cross_z(self, i, off):
        return self.z[i][:, None] + 0 * off

    def surface_z(self, s, t, f):
        return self.z[0]


def test_paving_does_not_reach_through_a_level_wall():
    m = Mesh()
    up = (0, 0, 1)
    uv = [(0, 0)] * 3
    m.add_tri("pave_asphalt", [(5, 1.5, 10.0), (6, 1.5, 10.0), (5, 2.5, 11.0)], up, uv)       # through the wall
    m.add_tri("pave_asphalt", [(5, 0.5, 10.0), (6, 0.5, 10.0), (5, 1.5, 10.0)], up, uv)       # on the lower road
    m.add_tri("pave_asphalt", [(5, 2.2, 11.0), (6, 2.2, 11.0), (5, 3.5, 11.0)], up, uv)       # on the upper one
    m.add_tri("pave_asphalt", [(30, 1.5, 10.0), (31, 1.5, 10.0), (30, 2.5, 11.0)], up, uv)    # beyond the wall's end
    assert roads.off_level_walls(m, [_Road(10.0, True), _Road(11.0, False)]) == 1
    assert len(m.parts["pave_asphalt"].indices) == 3


def _net(q, h):
    way = SimpleNamespace(tags={"railway": "rail"}, pts=q)
    return [(way, q, q[:, 1], np.full(len(q), h), np.full(len(q), h))]


def test_a_portal_where_the_track_enters_the_hill():
    q = np.column_stack([np.zeros(6), np.linspace(0, 50, 6)])
    tun = SimpleNamespace(tags={"railway": "rail", "tunnel": "yes"}, pts=np.array([[0.0, 50.0], [0.0, 200.0]]))
    hill = lambda x, y: 10.0 if y < 51 else 20.0
    m = railportals.build([tun], _net(q, 10.4), hill, log=lambda *_: None)
    P = np.concatenate([np.asarray(p.positions, float) for p in m.parts.values()])
    assert abs(P[:, 1].min() - 49.0) < 1e-6 and 17 < P[:, 2].max() < 19
    dark = np.asarray(m.parts["rw_dark"].positions, float)
    assert np.allclose(dark[:, 1], 49.7)
    nd = np.asarray(m.parts["rw_dark"].normals, float)
    assert (nd[:, 1] < -0.9).all()                       # it faces the train
    # no hill over it (a slab over a station): nothing
    assert not railportals.build([tun], _net(q, 10.4), lambda x, y: 10.0, log=lambda *_: None).parts


def test_no_posts_where_there_is_no_ground():
    roof = [np.array([(0, 0, 14.0), (12, 0, 14.0), (12, 12, 14.0), (0, 12, 14.0)], float)]
    m = Mesh()
    buildings._canopy_posts(m, roof, 10.0, ground=lambda x, y: np.where(np.asarray(x) > 6, np.nan, 10.0))
    P = np.concatenate([np.asarray(p.positions, float) for p in m.parts.values()])
    assert len(P) and np.isfinite(P).all() and P[:, 0].max() < 7
