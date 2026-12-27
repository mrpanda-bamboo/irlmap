"""Faults seen in the finished towns: kinked rails, tilted platforms, walls over rails, wires through houses."""

import numpy as np
import pytest

from irlmap import native
from irlmap.mesh import Mesh
from irlmap.scene import overhead, railinfra, railways, tram


class Step:
    """A paving with a step of 15 cm under one of the two rails."""

    def height(self, p, near=None):
        p = np.asarray(p)
        return np.where((p[:, 0] > 10.0) & (p[:, 1] > 0.0), 0.15, 0.0)


def test_rail_climbs_a_step_under_one_side():
    n = 81
    pts = np.column_stack([np.linspace(0, 20, n), np.zeros(n)])
    mesh = Mesh()
    tram._embed(mesh, pts, np.tile([0.0, 1.0], (n, 1)), 1.0, Step(), np.zeros(n), np.ones(n, bool))
    part = mesh.parts["rl_tram"]
    v = np.asarray(part.positions)[np.asarray(part.indices).reshape(-1, 3)]
    e = np.roll(v, -1, axis=1) - v
    run = np.linalg.norm(e[..., :2], axis=2)
    assert (np.abs(e[..., 2]) / np.maximum(run, 1e-6))[run > 0.15].max() < 0.14


def test_platform_between_tracks_of_two_heights_is_level_across():
    x = np.arange(0, 100, 8.0)
    pts = np.vstack([np.column_stack([x, np.zeros(len(x))]), np.column_stack([x[::-1], np.full(len(x), 6.0)])])
    z = np.r_[np.full(len(x), 1.0), np.full(len(x), 3.0)]
    top, off = railinfra._even_top(pts, z, np.ones(len(z), bool), np.zeros(len(z)))
    assert np.allclose(top, 1.0, atol=0.01)               # (the side nearer to the ground)
    assert off[len(x):].all() and not off[:len(x)].any()


def test_platform_follows_the_climb_of_its_track():
    x = np.arange(0, 200, 8.0)
    pts = np.vstack([np.column_stack([x, np.zeros(len(x))]), np.column_stack([x[::-1], np.full(len(x), 6.0)])])
    z = pts[:, 0] * 0.02
    top, off = railinfra._even_top(pts, z, np.ones(len(z), bool), np.zeros(len(z)))
    assert np.abs(top - z).max() < 0.3 and not off.any()


def test_deck_goes_on_where_its_track_comes_down():
    p = np.column_stack([np.arange(0, 40, 0.5), np.zeros(80)])
    t = railways._Track(p, np.full(80, 5.0), np.full(80, 4.6), 1.435)
    on = railways._runs_on([t])
    z = np.full(3, 5.0 - railways.RAIL_H - railways.BALLAST_H)
    assert on(np.array([[10.0, 0.5], [10.0, 2.9], [60.0, 0.0]]), z).tolist() == [True, False, False]
    assert not on(np.array([[10.0, 0.5]]), z[:1] + 3).any()


@pytest.mark.skipif(native.lib is None, reason="needs the native library")
def test_wire_ends_at_the_house_and_goes_on_behind_it():
    mesh = Mesh()
    railinfra._tube(mesh, "cat_wire", (0, 0, 6), (30, 0, 6), 0.016)
    railinfra._tube(mesh, "cat_wire", (0, 9, 6), (30, 9, 6), 0.016)
    wall = lambda x, s: np.array([[(x, -5, 0), (x, 5, 0), (x, 5, 9)][::s], [(x, -5, 0), (x, 5, 9), (x, -5, 9)][::s]], float)
    house = np.concatenate([wall(10.0, -1), wall(20.0, 1)])
    assert overhead.clip_wires(mesh, house) == 1
    x = np.asarray(mesh.parts["cat_wire"].positions).reshape(-1, 12, 3)
    near = x[np.abs(x[:, 0, 1]) < 1]
    assert len(x) == 3 and len(near) == 2
    spans = sorted((q[:, 0].min(), q[:, 0].max()) for q in near)
    assert spans[0][1] < 10.0 and spans[1][0] > 20.0


class Way:
    def __init__(self, pts, **tags):
        self.pts, self.tags, self.id = np.asarray(pts, float), tags, id(self)


class Cutting:
    """Ground at 9 m, a cutting at 3 m between x = 0 and x = 30."""

    def sample(self, x, y):
        return 3.0 if 0.0 < x < 30.0 else 9.0


def test_short_bridge_reaches_the_edge_of_the_cutting():
    from irlmap.scene import bridges
    a = Way([(-60, 0), (4, 0)], highway="tertiary")
    b = Way([(4, 0), (24, 0)], highway="tertiary", bridge="yes")
    c = Way([(24, 0), (90, 0)], highway="tertiary")
    assert bridges.reach_ground([a, b, c], Cutting(), lambda *_: None) == 2
    assert -1.5 < b.pts[0][0] < 0.1 and 29.9 < b.pts[-1][0] < 31.5
    assert np.allclose(a.pts[-1], b.pts[0]) and np.allclose(c.pts[0], b.pts[-1])


def test_bridge_with_ground_at_its_ends_stays():
    from irlmap.scene import bridges
    a, b = Way([(-60, 0), (-2, 0)], highway="tertiary"), Way([(-2, 0), (32, 0)], highway="tertiary", bridge="yes")
    assert bridges.reach_ground([a, b], Cutting(), lambda *_: None) == 0
