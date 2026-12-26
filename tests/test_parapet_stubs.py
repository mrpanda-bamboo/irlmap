import numpy as np

from irlmap.scene.bridges import _no_stubs


def test_short_piece_at_the_end_of_a_bridge():
    b = np.array([True] * 8 + [False] * 3)
    assert _no_stubs(b, alone=True).all()
    assert (_no_stubs(b) == b).all()                       # the next piece carries it on


def test_whole_and_long_parapets_stay():
    assert not _no_stubs(np.zeros(4, bool), alone=True).any()
    b = np.array([True] * 3 + [False] * 9)
    assert (_no_stubs(b, alone=True) == b).all()
