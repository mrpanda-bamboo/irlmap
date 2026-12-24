"""Faults found by the virtual drive (2026-12-23): levels mixed up, ground in tubes, asphalt cliffs."""
from types import SimpleNamespace as NS

import numpy as np

from irlmap.mesh import Mesh
from irlmap.scene import paved, tunnels, validate


def test_flat_kit_on_a_bridge_is_not_pulled_down(monkeypatch):
    monkeypatch.setattr(validate, "_zcap", lambda roads, xy, m, g, cell=16.0, which=None: np.full(len(xy), 1.0))
    for mat, want in (("sw_walk", 8.0), ("bw_x", 1.0)):
        m = Mesh()
        m.add_quad(mat, [(0, 0, 8.0), (1, 0, 8.0), (1, 1, 8.0), (0, 1, 8.0)], (0, 0, 1), [(0, 0)] * 4)
        validate.clear_mesh(m, [], 0.0, 0.0)
        assert np.allclose(np.asarray(m.parts[mat].positions)[:, 2], want)
    m = Mesh()
    m.add_quad("sw_walk", [(0, 0, 1.5), (1, 0, 1.5), (1, 1, 1.5), (0, 1, 1.5)], (0, 0, 1), [(0, 0)] * 4)
    validate.clear_mesh(m, [], 0.0, 0.0)
    assert np.allclose(np.asarray(m.parts["sw_walk"].positions)[:, 2], 1.0)


def test_paving_hanging_down_a_bank_is_dropped():
    m = Mesh()
    m.add_quad("pave_asphalt", [(0, 0, 3.0), (1, 0, 3.0), (1, 1, 3.0), (0, 1, 3.0)], (0, 0, 1), [(0, 0)] * 4)
    before = {k: np.asarray(p.positions, float) for k, p in m.parts.items()}
    n = len(np.asarray(m.parts["pave_asphalt"].indices).reshape(-1, 3))
    assert paved.drop_lowered(m, before) == 0
    p = m.parts["pave_asphalt"]
    p.positions = [(x, y, 0.0 if x > 0.5 else z) for x, y, z in p.positions]
    assert paved.drop_lowered(m, before) == n and len(p.indices) == 0


def test_ground_in_a_tube_is_cut(monkeypatch):
    r = NS(pts=np.array([[0.0, 0], [10, 0], [20, 0]]), z=np.zeros(3), hw=3.0)
    monkeypatch.setattr(tunnels, "tunnels", lambda roads: [0])
    P = np.array([[5, -1, 2.0], [6, -1, 2.0], [5, 1, 2.0],            # in the lane at 2 m
                  [5, -1, 6.0], [6, -1, 6.0], [5, 1, 6.0],            # the square above
                  [5, 8, 2.0], [6, 8, 2.0], [5, 9, 2.0]])            # beside the tube
    t = NS(positions=P, indices=np.arange(9).reshape(3, 3))
    assert tunnels.clear_tubes([t], [r], log=lambda m: None) == 1
    assert t.indices.tolist() == [[3, 4, 5], [6, 7, 8]]


def test_upright_paving_is_dropped_but_a_steep_driveway_stays():
    m = Mesh()
    m.add_quad("pave_asphalt", [(0, 0, 0.0), (1, 0, 3.0), (1, 1, 3.0), (0, 1, 0.0)], (0, 0, 1), [(0, 0)] * 4)
    m.add_quad("pave_b", [(0, 0, 0.0), (10, 0, 2.5), (10, 1, 2.5), (0, 1, 0.0)], (0, 0, 1), [(0, 0)] * 4)
    assert paved.drop_cliffs(m) > 0
    assert len(m.parts["pave_asphalt"].indices) == 0 and len(m.parts["pave_b"].indices) > 0


def test_forking_tubes_share_one_floor_until_they_are_apart(monkeypatch):
    from irlmap.scene import roads as R

    class Tube(NS):
        def surface_z(self, si, t, off):
            return self.z[si] + t * (self.z[si + 1] - self.z[si])
    x = np.arange(0, 121.0)
    mk = lambda y, z, rank: Tube(pts=np.column_stack([x, y]), z=z, hw=3.0, tunnel=True, keep=None, linked=set(), rank=rank)  # noqa: E731
    main = mk(0 * x, np.zeros(len(x)), 2)
    side = mk(x * 0.2, np.r_[0.0, np.full(len(x) - 1, 2.0)], 1)        # leaves the main tube at the same node
    monkeypatch.setattr(R, "_key", lambda roads, k: roads[k].rank)
    assert R.tunnel_forks([main, side]) == 1
    near = x * 0.2 < R.FORK_NEAR * 6.0
    assert np.abs(side.z[near]).max() < 0.05 and abs(side.z[-1] - 2.0) < 0.05
    assert np.abs(np.diff(side.z)).max() < 0.13 and np.abs(main.z).max() == 0
