"""Heights of trams where two bridges lie over each other, and house walls that end above the ground."""
from types import SimpleNamespace

import numpy as np

from irlmap.mesh import Mesh
from irlmap.scene import closed, tracks


def _way(pts, **tags):
    return SimpleNamespace(id=1, pts=np.asarray(pts, float), tags={"railway": "tram", **tags})


class _Surf:
    """Two surfaces: a deck at 10 m over x 60..200 and (optionally) one at `low` over the same stretch."""

    def __init__(self, low=None):
        self.low = low

    def height(self, pts, near):
        pts, near = np.atleast_2d(pts), np.broadcast_to(np.asarray(near, float), (len(np.atleast_2d(pts)),))
        on = (pts[:, 0] > 60) & (pts[:, 0] < 200)
        z = np.where(on, 10.0, np.nan)
        if self.low is not None:
            z = np.where(on & (np.abs(near - self.low) < np.abs(near - 10.0)), self.low, z)
        return z


def _net(ways, surf, deck):
    return tracks.Network(ways, lambda x, y: 0.0, surf, deck)


def test_a_tram_ramp_that_ends_under_a_road_bridge_stays_down():
    """The end of the ramp lay under the main bridge and took its height: rails jumped up 6 m."""
    ways = [_way([[-100, 0], [80, 0]], bridge="yes", layer="1"), _way([[80, 0], [200, 0]]), _way([[-200, 0], [-100, 0]])]
    ramp = lambda x, y: 10.0 if x > 60 else max(6.0 - 0.08 * abs(x + 10), 0.0)
    net = _net(ways, _Surf(), ramp)
    for w, q, s, H, G in net:
        if not tracks.on_bridge(w):
            assert np.abs(H).max() < 0.9, (q[:, 0], H)
        assert (np.abs(np.diff(H)) <= 0.115 * np.diff(s) + 0.02).all()
        if tracks.on_bridge(w):
            assert H.max() > 4.0          # (the ramp itself is still one)


def test_a_tram_on_the_lower_of_two_bridges():
    ways = [_way([[70, 0], [190, 0]], bridge="yes"), _way([[0, 0], [70, 0]]), _way([[190, 0], [260, 0]])]
    net = _net(ways, _Surf(low=1.8), lambda x, y: 10.0 if 60 < x < 200 else 0.0)
    assert max(H.max() for _, _, _, H, _ in net) < 2.5


def test_a_bridge_with_its_own_approach_ramps_keeps_its_height():
    ways = [_way([[70, 0], [190, 0]], bridge="yes")]
    net = _net(ways, _Surf(), lambda x, y: 10.0 if 60 < x < 200 else 0.0)
    assert np.allclose(next(iter(net))[3], 10.0, atol=0.2)


def _wall(z0, z1):
    m = Mesh()
    for tri in (((0, 0, z0), (6, 0, z0), (6, 0, z1)), ((0, 0, z0), (6, 0, z1), (0, 0, z1))):
        m.add_tri("irl_wall_1", tri, (0, -1, 0), [(x / 4, z / 4) for x, _, z in tri])
    return m


GROUND = np.array([[[-20, -20, 0], [20, -20, 0], [20, 20, 0]], [[-20, -20, 0], [20, 20, 0], [-20, 20, 0]]], float)


def _low(m):
    p = m.parts["irl_wall_1"]
    return np.asarray(p.positions)[:, 2].min(), np.size(p.indices) // 3


def test_a_wall_ending_above_the_ground_is_carried_down():
    m = _wall(2.0, 9.0)
    n = closed.feet_down({(0, 0): (m, np.zeros(2))}, GROUND, lambda q: np.zeros(len(q), bool), lambda *_: None)
    assert n and _low(m)[0] < -0.2


def test_ways_through_and_roof_edges_stay_open():
    over = _wall(2.0, 9.0)
    closed.feet_down({(0, 0): (over, np.zeros(2))}, GROUND, lambda q: np.ones(len(q), bool), lambda *_: None)
    assert _low(over) == (2.0, 2)
    fascia = _wall(3.5, 4.0)          # the edge of a platform roof
    closed.feet_down({(0, 0): (fascia, np.zeros(2))}, GROUND, lambda q: np.zeros(len(q), bool), lambda *_: None)
    assert _low(fascia) == (3.5, 2)
    deep = _wall(-1.0, 9.0)
    closed.feet_down({(0, 0): (deep, np.zeros(2))}, GROUND, lambda q: np.zeros(len(q), bool), lambda *_: None)
    assert _low(deep) == (-1.0, 2)


def test_deck_is_widened_where_a_track_runs_at_its_edge():
    from irlmap.scene import tram

    class Deck:                      # a deck 10 m wide, 6 m up
        def height(self, q, near=None):
            return np.where(np.abs(q[:, 1]) < 5, 6.0, np.nan)
    for n in (5, 200):               # (a piece shorter than the easing as well)
        left = np.tile([0.0, 1.0], (n, 1))
        for y, want in ((4.0, True), (0.0, False)):
            pts = np.column_stack([np.arange(n) * 0.5, np.full(n, y)])
            assert tram._at_edge(pts, left, np.full(n, 6.0), np.ones(n, bool), Deck()).all() == want


def test_tram_bridge_under_a_high_deck_does_not_fall_to_the_ground():
    from irlmap.scene import tram
    n = 60
    h, zg = np.full(n, 403.5), np.full(n, 402.3)
    zg[:20], zg[40:] = 400.0, 400.0                  # river either side of a bank 1.2 m under the tram's deck
    z = np.full(n, np.nan)
    z[24:36] = 413.5                                 # the main bridge far above, seen where nothing else is
    street, up = tram._raised(h, z, zg)
    assert up.all() and not street.any()


def test_approach_does_not_dip_at_the_bridge_end():
    from irlmap.scene import tram
    h, zg = np.full(30, 404.5), np.full(30, 404.5)
    zg[-1] = 402.4
    street, up = tram._raised(h, np.full(30, np.nan), zg)
    assert up[-1] and not up[:-1].any()


def test_tram_cuts_into_a_bank():
    from irlmap.scene import tram
    assert np.allclose(tram._bare(np.array([5.0, 5.0, 5.0]), np.array([5.3, 6.5, 4.0])), [5.0, 5.8, 4.05])
