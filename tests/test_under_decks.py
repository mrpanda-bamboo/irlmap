"""Ways mapped under a bridge but built at deck height end at the bridge (roads.cut_under_decks)."""
import numpy as np

from irlmap.scene import roads as R


def _road(i, kind, a, b, z, prio, bridge=False, nodes=None):
    n = int(np.hypot(*(np.subtract(b, a)))) + 1
    p = np.linspace(a, b, n)
    r = R.Road(i, kind, p.astype(float), 8.0 if prio > 5 else 3.0, 2, False, bridge, "asphalt", prio, prio > 5)
    r.z = np.full(n, float(z))
    r.nodes = np.array([a, b] if nodes is None else nodes, float)
    return r


def _cut(z, nodes=None, prio=1):
    B = _road(1, "primary", (-20, 0), (20, 0), 10.0, 8, bridge=True, nodes=[(-20, 0), (0, 0), (20, 0)])
    t = _road(2, "track", (0, -30), (0, 30), z, prio, nodes=nodes)
    rs = [B, t]
    return R.cut_under_decks(rs, R.SegmentIndex(rs, bridges=True)), t


def test_way_at_deck_height_is_cut_only_at_the_bridge():
    n, t = _cut(10.2)
    assert n == 1
    y = t.pts[:, 1]
    assert not t.keep[np.abs(y) < 4.0].any() and t.keep[np.abs(y) > 9.0].all()


def test_real_underpass_and_real_junction_stay():
    assert _cut(4.0)[0] == 0
    assert _cut(10.0, nodes=[(0, -30), (0, 0), (0, 30)])[0] == 0


def test_streets_are_never_cut():
    assert _cut(10.2, prio=6)[0] == 0
