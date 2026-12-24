"""Round A (levels): bridge decks keep CLEAR headroom over roads they cross (#5), and two roads side by
side at different levels end at one line with a retaining wall between them (#7)."""
import numpy as np

from irlmap.scene import roads as R
from irlmap.scene import validate as V
from irlmap.sources.osm import Way


class _Region:
    def contains(self, x, y):
        return np.ones(np.shape(x), bool)


class Terrace:
    """Flat ground at 500 m south of y = 3, a 1.6 m higher terrace north of it (a retaining wall)."""
    def sample(self, x, y):
        y = np.asarray(y, float)
        return 500.0 + 1.6 / (1.0 + np.exp(-(y - 3.0) * 8.0)) + 0.0 * np.asarray(x, float)


class Flat:
    def sample(self, x, y):
        return np.full(np.shape(x), 500.0)


def W(i, pts, **t):
    t.setdefault("highway", "secondary")
    return Way(i, t, np.asarray(pts, float))


def _two_levels():
    # centrelines 6 m apart, 7 m wide each: the carriageways overlap by 1 m, 1.6 m apart in height
    rs = R.build([W(1, [[-150, -0.5], [150, -0.5]], width="7", name="Unten"),
                  W(2, [[-150, 5.5], [150, 5.5]], width="7", name="Oben")], _Region())
    idx = R.profiles(rs, Terrace(), log=lambda m: None)
    lo = next(k for k, r in enumerate(rs) if r.name == "Unten")
    hi = next(k for k, r in enumerate(rs) if r.name == "Oben")
    return rs, idx, lo, hi


def test_two_levels_are_counted_then_cut_with_a_wall():
    rs, idx, lo, hi = _two_levels()
    assert rs[hi].z.mean() - rs[lo].z.mean() > 1.2
    before = V.Report()
    V.check_levels(rs, before)
    assert before.level_cliffs > 50                  # the upper edge stood inside the lower road
    metres = R.level_cuts(rs, log=lambda m: None)
    assert metres > 200
    after = V.Report()
    V.check_overlaps(rs, idx, after)                  # (runs check_levels too)
    assert after.level_cliffs == 0, after
    mid = len(rs[lo].pts) // 2
    # both end at the same line, in the middle of the 1 m overlap (local y ~ 2.5)
    c_lo = rs[lo].pts[mid, 1] + rs[lo].cut[mid, 1] * np.sign(rs[lo].dirs()[mid, 0])
    c_hi = rs[hi].pts[mid, 1] + (rs[hi].cut[mid, 0] if rs[hi].dirs()[mid, 0] > 0 else -rs[hi].cut[mid, 1])
    assert abs(c_lo - 2.5) < 0.35 and abs(c_hi - 2.5) < 0.35, (c_lo, c_hi)
    assert rs[lo].cut_low.any() and not rs[hi].cut_low.any()
    walls = R.level_walls(rs)
    P = np.asarray(walls.parts["irl_concrete"].positions)
    assert len(P) and P[:, 2].max() > rs[hi].z.max() + 0.2 and P[:, 2].min() < rs[lo].z.min()
    # no vertex of the lower ribbon reaches beyond the wall line, none of the upper one below it
    for name, r, mesh in R.ribbons(rs, index=idx):
        Q = np.concatenate([np.asarray(p.positions) for p in mesh.parts.values()])
        inner = np.abs(Q[:, 0]) < 140
        if r is rs[lo]:
            assert Q[inner, 1].max() < 2.5 + 0.4
        else:
            assert Q[inner, 1].min() > 2.5 - 0.4


def test_roads_at_one_level_are_not_cut():
    rs = R.build([W(1, [[-150, -0.5], [150, -0.5]], width="7", name="A"),
                  W(2, [[-150, 5.5], [150, 5.5]], width="7", name="B")], _Region())
    R.profiles(rs, Flat(), log=lambda m: None)
    assert R.level_cuts(rs, log=lambda m: None) == 0
    assert all(r.cut is None for r in rs)


def test_level_ground_lowers_terrain_beside_the_wall():
    rs, idx, lo, hi = _two_levels()
    R.level_cuts(rs, log=lambda m: None)

    class Tile:
        i, j = 0, 0
        positions = np.array([[50.0, y, 501.6] for y in np.arange(-6.0, 10.0, 0.5)])
    t = Tile()
    n = R.level_ground([t], rs)
    assert n > 0
    zlo = rs[lo].z[np.argmin(np.abs(rs[lo].pts[:, 0] - 50))]
    P = t.positions
    lower_side = (P[:, 1] > -0.5) & (P[:, 1] < 2.3)
    assert (P[lower_side, 2] < zlo).all()
    # (just behind the wall it goes down too, hidden under the upper road)
    assert (P[P[:, 1] > 4.2, 2] == 501.6).all()         # the terrace farther behind stays


def _bridge_over_road():
    # a street with a bridge piece crossing a road at grade (no surface model: the deck lies flat on it)
    ways = [W(1, [[0, -300], [0, -90]], name="Brueckenstrasse"),
            W(2, [[0, -90], [0, 90]], name="Brueckenstrasse", bridge="yes"),
            W(3, [[0, 90], [0, 300]], name="Brueckenstrasse"),
            W(4, [[-200, 0], [200, 0]], highway="tertiary", name="Unterfuehrung")]
    rs = R.build(ways, _Region())
    R.profiles(rs, Flat(), log=lambda m: None)
    return rs


def test_bridge_deck_lifted_for_headroom():
    rs = _bridge_over_road()
    rep = V.Report()
    V.check_clearance(rs, rep)
    assert rep.low_clearance == 0 and rep.min_headroom is not None and rep.min_headroom >= R.CLEAR - 0.06, rep
    br = next(r for r in rs if r.bridge)
    under = next(r for r in rs if r.name == "Unterfuehrung")
    assert np.allclose(under.z, 500.0, atol=0.05)       # the road below is not moved
    assert br.z.max() > 500.0 + R.CLEAR + R.DECK - 0.1
    g = np.abs(np.diff(br.z)) / R.STEP
    assert g.max() <= R.CLEAR_GRADE_MAX + 0.01
    assert abs(br.z[0] - 500.0) < 0.05 and abs(br.z[-1] - 500.0) < 0.05   # ends stay on their roads


def test_clearance_check_counts_a_low_deck():
    rs = _bridge_over_road()
    br = next(r for r in rs if r.bridge)
    br.z = np.full(len(br.z), 502.0)                      # 1.1 m under the deck
    rep = V.Report()
    V.check_clearance(rs, rep)
    assert rep.low_clearance == 1 and abs(rep.min_headroom - 1.1) < 0.1 and not rep.ok


def test_bridges_joined_at_a_node_meet_at_one_height():
    """Two decks of one viaduct starting at the same node (Basel Heuwaage stood 1.1 m apart there)."""
    class Deck:
        def sample(self, x, y):
            x, y = np.asarray(x, float), np.asarray(y, float)
            return np.where(y > 2, 507.0, 506.0)        # the surveyed decks differ by 1 m

    ways = [W(1, [[-200, 0], [-60, 0]], highway="primary", name="Viadukt"),
            W(2, [[-60, 0], [60, 0]], highway="primary", name="Viadukt", bridge="yes"),
            W(3, [[60, 0], [200, 0]], highway="primary", name="Viadukt"),
            W(4, [[0, 0], [10, 40], [20, 100]], highway="secondary", name="Rampe", bridge="yes"),
            W(5, [[20, 100], [30, 250]], highway="secondary", name="Rampe")]
    rs = R.build(ways, _Region())
    R.profiles(rs, Flat(), log=lambda m: None, deck=Deck().sample)
    main = next(r for r in rs if r.bridge and r.name == "Viadukt")
    ramp = next(r for r in rs if r.bridge and r.name == "Rampe")
    k = int(np.argmin(np.hypot(*(main.pts - np.array([0.0, 0.0])).T)))
    e = 0 if np.hypot(*ramp.pts[0]) < 1 else len(ramp.pts) - 1
    assert abs(ramp.z[e] - main.z[k]) < 0.1, (ramp.z[e], main.z[k])
