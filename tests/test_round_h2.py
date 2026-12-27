"""Faults seen in the finished towns: kinked rails, tilted platforms, walls over rails, wires through houses."""

import numpy as np
import pytest

from irlmap import native
from irlmap.mesh import Mesh
from irlmap.scene import overhead, railinfra, railways, roads, tram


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


def test_buffer_stops_at_tram_sidings_and_beside_another_dead_end():
    from types import SimpleNamespace as NS
    from irlmap.mesh import Mesh
    from irlmap.scene import railinfra as ri

    def track(y, tram, tags):
        pts = np.column_stack([np.arange(0, 41, 2.0), np.full(21, float(y))])
        d = np.tile([1.0, 0.0], (21, 1))
        on = np.ones(21, bool)
        return NS(pts=pts, dir=d, z=np.zeros(21), rail=on, good=on, tram=tram, tags=tags)

    def count(tracks, street=lambda p: False):
        grid = ri._Grid(16.0)
        for t in tracks:
            for p in t.pts:
                grid.add(p, (p, None))
        return ri._buffers(Mesh(), tracks, grid, lambda x, y: 0.0, (), street)

    assert count([track(0, False, {})]) == 2
    assert count([track(0, True, {"service": "yard"})]) == 2
    assert count([track(0, True, {})]) == 0                                       # a line in a street
    assert count([track(0, True, {"service": "yard"})], lambda p: True) == 0      # never on a carriageway
    a, b = track(0, False, {}), track(1.5, False, {})
    b.pts = b.pts + [1.0, 0.0]                                                    # ends a metre further on beside it
    assert count([a, b]) == 4


def test_track_does_not_dive_into_the_hollow_behind_a_short_bridge():
    """Bridge deck and street at 10 m, the ground at the bridge's foot at 5 m for the last points of the bridge."""
    from irlmap.scene import tracks as K
    ways = [Way([(-80, 0), (0, 0)], railway="tram", bridge="yes"), Way([(0, 0), (80, 0)], railway="tram")]
    ground = lambda x, y: 0.0 if x < -20 else 5.0 if x < 8 else 10.0
    net = K.Network(ways, ground, None, lambda x, y: 10.0 if x < -20 else ground(x, y))
    H = np.concatenate([H for _, q, s, H, zg in net])
    assert H.min() > 9.0 and H.max() < 11.0


def test_no_line_through_a_zebra():
    from irlmap.scene import roads as R
    pts = np.column_stack([np.arange(0.0, 101.0), np.zeros(101)])
    r = R.Road(1, "secondary", pts, 7.0, 2, False, False, "asphalt", 7, True)
    r.z = np.zeros(101)
    r.zebras.append((50.0, 1.75))
    R.assign_markings([r])
    assert r.mark[50] == "noe0c0" and r.mark[48] == "noe0c0"
    assert not r.mark[44].startswith("no") and not r.mark[56].startswith("no")


def test_island_outline_gets_points_between_far_corners():
    from irlmap.scene import signage
    ring = np.array([[0, 0], [40, 0], [40, 2], [0, 2]], float)
    out = signage._dense(ring, 2.0)
    assert np.linalg.norm(out - np.roll(out, -1, axis=0), axis=1).max() <= 2.0 + 1e-9
    assert all((np.abs(out - q).sum(axis=1) < 1e-9).any() for q in ring)


def test_asphalt_does_not_come_through_an_island():
    from irlmap.scene import signage
    ring = signage._dense(np.array([[0, 0], [20, 0], [20, 3], [0, 3]], float), 2.0)
    hump = lambda q, near: 0.2 * np.clip(1 - np.abs(q[:, 1] - 1.5), 0, 1)
    base = signage._over_asphalt(ring, np.zeros(len(ring)), hump)
    assert 0.05 < base.max() <= 0.2 and base.min() >= 0
    assert np.allclose(signage._over_asphalt(ring, np.zeros(len(ring)), lambda q, near: np.zeros(len(q))), 0)


def test_asphalt_settles_under_what_covers_it():
    from irlmap.mesh import Mesh
    from irlmap.scene import decks
    m = Mesh()
    p = m.part("pave_asphalt")
    p.positions = [(0, 0, 0.1), (4, 0, 0.1), (4, 4, 0.1), (0, 4, 0.1), (20, 0, 0.1), (24, 0, 0.1), (24, 4, 0.1)]
    p.normals, p.uvs = [(0, 0, 1)] * 7, [(0, 0)] * 7
    p.indices = [(0, 1, 2), (0, 2, 3), (4, 5, 6)]
    assert decks.settle(p, lambda q, near: np.where(q[:, 0] < 10, 0.05, np.nan)) == 4
    z = np.array(p.positions)[:, 2]
    assert np.allclose(z[:4], 0.04) and np.allclose(z[4:], 0.1)


def test_short_rest_of_a_link_has_no_lines():
    keep = np.array([0, 0, 1, 1, 1, 0, 0], bool)
    marks = np.full(7, "d3e0c0", object)
    assert set(roads.bare_scraps(marks, keep)[2:5]) == {"noe0c0"} and set(marks) == {"d3e0c0"}
    assert set(roads.bare_scraps(marks, np.array([1, 1, 1, 0, 0, 0, 0], bool))) == {"d3e0c0"}
