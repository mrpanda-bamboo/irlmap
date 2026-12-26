"""One network for all rails (scene/tracks.py) and what stands on it."""
from types import SimpleNamespace

import numpy as np

from irlmap.mesh import Mesh
from irlmap.scene import railways, tracks, tram


def _way(i, pts, **tags):
    return SimpleNamespace(id=i, tags={"railway": tags.pop("railway", "rail"), **tags}, pts=np.asarray(pts, float),
                           nodes=None)


def _lines(ways, ground, **kw):
    return {w.id: (q, H) for w, q, s, H, g in tracks.Network(ways, ground, **kw)}


def test_track_leaves_a_bridge_at_the_height_of_the_bridge():
    """A rail bridge ended up to 10 m above the track that goes on from it."""
    ways = [_way(1, [(0, 0), (0, 80)], bridge="yes"), _way(2, [(0, 80), (0, 500)])]
    ln = _lines(ways, lambda x, y: 400.0, deck=lambda x, y: 408.0 if y < 78 else 400.0)
    (q1, h1), (q2, h2) = ln[1], ln[2]
    assert abs(h1[-1] - h2[0]) < 1e-6 and h1.min() > 407.0
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(q2, axis=0).T))]
    assert np.abs(np.diff(h2) / np.diff(s)).max() < 0.06
    assert abs(h2[-1] - 400.0) < 0.6                                     # and comes down to the ground


def test_tracks_side_by_side_on_a_bridge_have_one_height():
    noisy = {0.0: 408.0, 4.5: 409.4}
    ways = [_way(k, [(x, 0), (x, 200)], bridge="yes") for k, x in enumerate(noisy)]
    ln = _lines(ways, lambda x, y: 400.0, deck=lambda x, y: noisy[min(noisy, key=lambda v: abs(v - x))])
    assert np.abs(ln[0][1] - ln[1][1]).max() < 0.35


def test_siding_in_a_street_has_no_ballast():
    sq = np.array([(-6.0, 100.0), (6.0, 100.0), (6.0, 400.0), (-6.0, 400.0)])
    yard = np.array([(-6.0, -200.0), (6.0, -200.0), (6.0, 100.0), (-6.0, 100.0)])
    out = tracks.classify([_way(1, [(0, -200), (0, 400)], service="spur")],
                          {"Strasse_Weg": [(sq, [])], "Bahn": [(yard, [])]}, log=lambda *a: None)
    kinds = {bool(tracks.in_street(w)) for w in out}
    assert kinds == {True, False}
    for w in out:
        assert (np.asarray(w.pts)[:, 1].mean() > 100) == bool(tracks.in_street(w))
    m = railways.build(out, [], None, lambda x, y: 400.0, lambda *a: None)
    assert np.asarray(m.parts["rl_ballast"].positions)[:, 1].max() < 125


def test_ballast_never_climbs_a_bank():
    m = railways.build([_way(1, [(0, 0), (0, 100)])], [], None, lambda x, y: 404.0 if x > 1.5 else 400.0,
                       lambda *a: None)
    assert np.asarray(m.parts["rl_slope"].positions)[:, 2].max() < 400.6


def test_tram_rails_never_stand_upright():
    ways = [_way(1, [(0, 0), (0, 60)], railway="tram", bridge="yes"), _way(2, [(0, 60), (0, 300)], railway="tram")]
    rails, _, _ = tram.build(ways, [], None, lambda x, y: 400.0, Mesh(),
                             deck=lambda x, y: 406.0 if y < 58 else 400.0, log=lambda *a: None)
    for mat, part in rails.parts.items():
        P = np.asarray(part.positions, float)[np.asarray(part.indices, int).reshape(-1, 3)]
        z, y = np.ptp(P[:, :, 2], axis=1), np.ptp(P[:, :, 1], axis=1)
        assert (z < 0.35 + 0.1 * y).all(), mat


def test_a_tree_over_the_bridge_is_no_tram_line():
    """A tram on a road bridge climbed 11 m over it, where the surface model shows the tree standing there."""
    class Deck:
        def height(self, pts, near=None):
            p = np.asarray(pts, float)
            return np.where((np.abs(p[:, 0]) > 1.5) & (np.abs(p[:, 0]) < 6) & (p[:, 1] < 200), 410.0, np.nan)
    ways = [_way(1, [(0, 0), (0, 200)], railway="tram", bridge="yes")]
    ln = _lines(ways, lambda x, y: 400.0, surf=tracks.Surfaces(Deck()), deck=lambda x, y: 421.0 if 80 < y < 130 else 410.0)
    assert np.abs(ln[1][1] - 410.0).max() < 0.3


def test_no_track_is_a_roller_coaster():
    ways = [_way(1, [(0, 0), (0, 300)], bridge="yes")]
    ln = _lines(ways, lambda x, y: 400.0, deck=lambda x, y: 420.0 if 100 < y < 180 else 406.0)
    q, h = ln[1]
    assert (np.abs(np.diff(h)) / np.hypot(*np.diff(q, axis=0).T)).max() < 0.072
