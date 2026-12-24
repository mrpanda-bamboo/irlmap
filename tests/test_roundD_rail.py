"""Round D: overhead lines, platforms, wagons and buffer stops (scene/railinfra.py)."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from irlmap.mesh import Mesh
from irlmap.scene import railinfra as RI
from irlmap.scene import railways, signage


class _NoRoads:
    def near(self, *a):
        return ()


def _way(i, pts, **tags):
    return NS(id=i, tags={"railway": "rail", "electrified": "contact_line", **tags}, pts=np.array(pts, float))


def _build(ways, areas=(), rings=(), ground=lambda x, y: 400.0 if -300 < x < 700 else None):
    signage._POLES.clear()
    rails = railways.build(ways, [], _NoRoads(), ground, log=lambda *a: None)
    return RI.build(ways, list(areas), [rails], [], _NoRoads(), ground, list(rings), log=lambda *a: None), rails


def _pos(mesh, mat):
    return np.asarray(mesh.parts[mat].positions, float)


def test_double_track_has_masts_outside_and_wires_at_contact_height():
    kit, rails = _build([_way(1, [(0, 0), (400, 0)]), _way(2, [(0, 4), (400, 4)])])
    top = _pos(rails, "rl_head")[:, 2].max()
    low = _pos(kit, "cat_mast")
    foot = low[low[:, 2] < 401]
    assert len(foot) and ((foot[:, 1] < -2.5) | (foot[:, 1] > 6.5)).all()      # never between or on the tracks
    w = _pos(kit, "cat_wire")
    assert w[:, 2].min() == pytest.approx(top + RI.CONTACT, abs=0.05)


def test_wide_yard_gets_portals_and_no_mast_in_a_track():
    ways = [_way(k, [(0, 4.5 * k), (400, 4.5 * k)], service="yard") for k in range(6)]
    kit, _ = _build(ways)
    foot = _pos(kit, "cat_mast")
    foot = foot[foot[:, 2] < 401]
    for k in range(6):
        assert np.abs(foot[:, 1] - 4.5 * k).min() > 2.0


def test_track_without_overhead_line_has_none():
    kit, _ = _build([_way(1, [(0, 0), (300, 0)], electrified="no")])
    assert "cat_wire" not in kit.parts


def test_platform_edge_keeps_the_gauge_free():
    area = NS(id=9, tags={"railway": "platform"}, outers=[np.array([(50, 1.0), (250, 1.0), (250, 6), (50, 6)], float)], inners=[])
    kit, rails = _build([_way(1, [(0, 0), (400, 0)])], [area])
    p = _pos(kit, "sw_walk")
    assert p[:, 1].min() >= RI.PLATFORM_OFF - 0.01
    assert p[:, 2].max() == pytest.approx(_pos(rails, "rl_head")[:, 2].max() + RI.PLATFORM_H, abs=0.05)


def test_wagons_stay_clear_of_the_next_track():
    got = 0
    for i in range(1, 9):
        kit, _ = _build([_way(i, [(0, 0), (400, 0)], service="yard"), _way(100, [(0, 0.2), (150, 6), (400, 6)])])
        if "rw_body" in kit.parts:
            b = _pos(kit, "rw_body")
            b = b[np.abs(b[:, 1]) < 1.6]
            got += 1
            assert b[b[:, 0] > 3, 0].min() > 60          # not near the points where the tracks part (x < 3: buffer stop)
    assert got


def test_no_rails_built_nothing_hangs_in_the_air():
    assert RI.build([_way(1, [(0, 0), (90, 0)])], [], [Mesh()], [], _NoRoads(), lambda x, y: 0.0, []).is_empty()


def test_bridge_stays_up_over_a_street_wider_than_the_bridge_way():
    """The ground beside the street was cut away behind the bridge's ends, and the street below
    counted as the deck under the rails: the tracks dived to the street."""
    def ground(x, y):
        return 379.0 if abs(y) < 10 else 385.0

    def deck(x, y):
        return np.full(np.shape(x), 385.3)

    class Street:
        def height(self, pts, near=None):
            return np.where(np.abs(np.asarray(pts, float)[:, 1]) < 5, 379.0, np.nan)
    ways = [_way(1, [(0, -200), (0, -6)]), _way(2, [(0, -6), (0, 6)], bridge="yes"), _way(3, [(0, 6), (0, 200)])]
    out = railways._reach_ground(ways, ground, deck)
    assert np.abs(np.asarray(out[1].pts)[[0, -1], 1]).min() >= 10 and len(ways[1].pts) == 2
    assert np.allclose(out[0].pts[-1], out[1].pts[0]) and np.allclose(out[2].pts[0], out[1].pts[-1])
    mesh, vm = Mesh(), Mesh()
    on_m, via_m, _ = railways._on_bridges(mesh, out, [], ground, Street(), deck=deck, vmesh=vm)
    assert on_m == 0 and via_m > 18
    assert _pos(vm, "rl_ballast")[:, 2].min() > 384.5
    # nothing to carry on where the ground reaches the bridge's end
    flat = railways._reach_ground(ways, lambda x, y: 385.0, deck)
    assert all(a is b for a, b in zip(flat, ways))
