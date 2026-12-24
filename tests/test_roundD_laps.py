"""Round D: city laps (closed loops) as timing course, AI line and traffic lanes."""
import numpy as np

from irlmap import course
from irlmap.scene import citylap


def _grid(n=6, d=200.0):
    xy = {(i, j): (i * d, j * d) for i in range(n) for j in range(n)}
    adj = {}
    for (i, j) in xy:
        adj[(i, j)] = [((i + a, j + b), d, f"{'h' if b == 0 else 'v'}{j if b == 0 else i}")
                       for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)) if (i + a, j + b) in xy]
    return xy, adj


def test_leg_never_turns_round_and_respects_forbidden_turns():
    xy, adj = _grid()
    first = ((0, 0), (1, 0), "h0")
    leg = citylap._leg(xy, adj, {}, first, {(0, 0)}, set(), set())
    assert leg[0][1] != (0, 0) and leg[-1][1] == (0, 0)           # round the block, not back
    restr = {("h0", (1, 0)): ("no", {"v1"})}
    leg = citylap._leg(xy, adj, restr, first, {(1, 1)}, set(), set())
    assert leg[0][:2] == ((1, 0), (2, 0))


def test_core_drops_one_way_dead_ends():
    _, adj = _grid(3)
    adj[(2, 2)].append(("trap", 1.0, "x"))
    adj["trap"] = []
    assert "trap" not in citylap._core(adj) and len(citylap._core(adj)) == 9


def test_crossing_is_seen_but_a_plain_ring_is_not():
    ring = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    eight = np.array([[0, 0], [10, 10], [10, 0], [0, 10]], float)
    assert not citylap._crosses(ring) and citylap._crosses(eight)


def test_lap_course_has_one_line_and_the_full_length():
    a = np.linspace(0, 2 * np.pi, 201)
    road = {"step": 4.0, "loop": True, "pts": [[127 * np.cos(t), 400.0, 127 * np.sin(t)] for t in a], "hw": [3.5] * 201}
    c = course.default_course(road)
    assert c["loop"] and c["start"] == c["finish"] and abs(c["length"] - 2 * np.pi * 127) < 1
