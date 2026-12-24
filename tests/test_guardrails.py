"""Guard rails run through over bridge and approach; bridge ends are closed (user feedback, mountain road test)."""
import numpy as np

from irlmap.mesh import Mesh
from irlmap.scene import guardrails as G


def _run(x0, x1, y=5.0, z=100.0, rev=False):
    x = np.arange(x0, x1 + 0.5, 1.0)
    if rev:
        x = x[::-1]
    return np.column_stack([x, np.full(len(x), y)]), np.full(len(x), z), np.tile([0.0, 1.0], (len(x), 1))


def test_pieces_become_one_rail_whatever_their_direction():
    out = G.join([_run(0, 30), _run(31, 60, rev=True), _run(60, 90)])
    assert len(out) == 1
    x = np.sort(out[0][0][:, 0])
    assert x[0] == 0 and x[-1] == 90 and np.diff(x).max() < 1.6


def test_rails_of_two_levels_or_sides_stay_apart():
    a, b = _run(0, 30), _run(31, 60, z=103.0)
    assert len(G.join([a, b])) == 2
    c = _run(31, 60)
    assert len(G.join([a, (c[0], c[1], -c[2])])) == 2


def test_free_ends_go_down():
    m = Mesh()
    G.beam(m, *_run(0, 60))
    p = np.array(m.parts["rs_rail"].positions)
    mid = p[np.abs(p[:, 0] - 30) < 5]
    assert mid[:, 2].min() > 100.4 and mid[:, 2].max() < 100.8
    assert p[p[:, 0] < 0.5][:, 2].max() < 100.0 and p[p[:, 0] > 59.5][:, 2].max() < 100.0
