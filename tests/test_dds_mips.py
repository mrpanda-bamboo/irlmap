"""Lower mip levels keep the colour where alpha is 0 (roads went black with distance)."""
import numpy as np
from PIL import Image

from irlmap import dds


def _img(alpha):
    a = np.full((32, 32, 4), 90, np.uint8)
    a[..., 3] = alpha
    return Image.fromarray(a, "RGBA")


def test_mips_keep_colour_without_alpha():
    for cut in (False, True):
        for lv in dds._mip_chain(_img(0), cutout=cut):
            assert (np.asarray(lv)[..., :3] == 90).all()


def test_dxt5_mips_not_black():
    b = dds.encode_dxt5(_img(0))
    colours = np.frombuffer(b, np.uint8, offset=128).reshape(-1, 16)[:, 8:12]
    assert (colours.max(axis=1) > 0).all()


def test_cutout_mips_take_the_visible_colour():
    a = np.zeros((8, 8, 4), np.uint8)
    a[:, ::2] = (40, 160, 30, 255)          # leaf columns between black transparent ones
    lv = np.asarray(dds._mip_chain(Image.fromarray(a, "RGBA"), cutout=True)[1])
    assert abs(int(lv[0, 0, 1]) - 160) <= 2 and 120 <= lv[0, 0, 3] <= 135


def test_road_mips_mix_paint_and_asphalt():
    a = np.full((8, 8, 4), 80, np.uint8)
    a[..., 3] = 0
    a[:, ::2] = (240, 240, 240, 190)
    lv = np.asarray(dds._mip_chain(Image.fromarray(a, "RGBA"))[1])
    assert abs(int(lv[0, 0, 0]) - 160) <= 2
