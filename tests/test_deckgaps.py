"""Pits in a bridge deck: enclosed ones get asphalt, open ones stay."""
import numpy as np

from irlmap.mesh import Mesh
from irlmap.scene import closed, deckgaps, solid


def test_only_enclosed_pits():
    Z = np.full((200, 200), 10.0)
    drive = np.ones_like(Z, bool)
    Z[50:60, 50:66] = 3.0                      # enclosed
    Z[100:200, 100:104] = 3.0                  # a slit running out
    Z[20:60, 120:170] = 3.0                    # large: a real opening
    lab, good = deckgaps.pits(Z, drive)
    assert good == [lab[55, 55]]


def test_patch_is_level_with_its_rim():
    x = np.arange(40) * 0.25
    Z = np.full((40, 40), 5.0) + x * 0.1
    hole = np.zeros_like(Z, bool)
    hole[15:22, 15:25] = True
    Z[hole] = -3.0
    T, z = deckgaps._patch(Z, hole, x, x)
    assert len(T) and np.abs(T[..., 2] - (5.0 + T[..., 0] * 0.1)).max() < 0.03
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    assert (n[:, 2] > 0).all()


def test_roof_timber_is_the_back_of_the_tiles():
    m, d = Mesh(), Mesh()
    quad = [(0, 0, 3), (4, 0, 3), (4, 4, 5), (0, 4, 5)]
    uv = [(0, 0)] * 4
    m.add_quad("irl_roof_tile_0", quad, (0, -0.45, 0.9), uv)
    d.add_quad("irl_d_wood", [quad[0], *quad[:0:-1]], (0, 0.45, -0.9), uv)
    assert not solid.backs(m, also=[d]).parts and not solid.backs(d, solid.DETAIL, also=[m]).parts
    assert solid.backs(m).parts
