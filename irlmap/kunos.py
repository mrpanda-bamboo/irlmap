"""Photo textures borrowed from the user's own Assetto Corsa install (Kunos tracks).

Nothing is downloaded or redistributed: the textures are read from the local AC folder at build
time and embedded in the generated track, which only runs inside that same install.
"""

from __future__ import annotations

import io
from functools import lru_cache

import numpy as np
from PIL import Image

from . import ac
from .export import kn5

SOURCES = {   # texture name -> Kunos track file that contains it
    "ASPHALT_04.dds": "ks_black_cat_county/1.kn5",
    "ASPHALT_04_NM.dds": "ks_black_cat_county/1.kn5",
    "Grass19.dds": "ks_highlands/ks_highlands.kn5",
    "Concrete2_A.dds": "ks_highlands/ks_highlands.kn5",
    "pavement_alb3.dds": "ks_highlands/ks_highlands.kn5",
    "mount_rocks_mid.dds": "ks_highlands/ks_highlands.kn5",   # rock face with grass tufts, tileable
}
DETAIL_UV = 24.0    # road detail repeats per base UV unit (base UV: 0..1 across, 1 per 12 m along)
PHOTO_ACROSS = 512  # asphalt photo: rows covering one detail repeat across the road


@lru_cache(maxsize=None)
def _textures(src: str) -> dict:
    """All texture blobs of one Kunos kn5 (read once per build)."""
    path = ac.ac_root() / "content" / "tracks" / src
    if not path.exists():
        return {}
    try:
        return kn5.read(str(path), with_texture_data=True)[1]
    except Exception:   # unknown kn5 variant: fall back to procedural textures
        return {}


def neutral_detail(name: str, size=512) -> Image.Image | None:
    """Grey detail from a Kunos photo texture: luminance only, mean 0.5, so it adds fine structure
    to an aerial photo (multiplied with a factor of 2) without changing its colour."""
    img = image(name)
    if img is None:
        return None
    a = np.asarray(img.convert("L").resize((size, size), Image.LANCZOS)).astype(np.float32) / 255
    a = 0.5 + 0.5 * (a - a.mean()) / max(float(a.std()) * 2.2, 1e-3) * 0.5
    g = np.clip(a, 0, 1) * 255
    return Image.fromarray(np.dstack([g, g, g]).astype(np.uint8), "RGB")


@lru_cache(maxsize=None)
def image(name: str) -> Image.Image | None:
    src = SOURCES.get(name)
    if src is None:
        return None
    blob = _textures(src).get(name)
    if blob is None:
        return None
    try:
        return Image.open(io.BytesIO(blob)).convert("RGB")
    except Exception:   # unreadable texture: fall back to procedural textures
        return None


def _seamless_x(a: np.ndarray, frac=0.18) -> np.ndarray:
    """Make the left/right borders of an image tile by cross-fading the overlap."""
    n = a.shape[1]
    k = int(n * frac)
    body = a[:, :n - k].astype(np.float32)
    tail = a[:, n - k:].astype(np.float32)
    w = np.linspace(0, 1, k)[None, :, None]
    body[:, :k] = tail * (1 - w) + body[:, :k] * w
    return body


def asphalt_detail(width_m: float, size=512):
    """(diffuse detail, detail normal) for a road of this width, or None without the Kunos files.

    The base road UV is stretched (u: whole width, v: 12 m), so the photo is resampled per width to
    keep the stones round: one repeat spans width/DETAIL_UV across and 12/DETAIL_UV along."""
    d, n = image("ASPHALT_04.dds"), image("ASPHALT_04_NM.dds")
    if d is None or n is None:
        return None
    out = []
    for img, scale in ((d, 1.0), (n, n.size[1] / d.size[1])):
        a = np.asarray(img)
        across_px = PHOTO_ACROSS * scale
        along_px = int(min(a.shape[1], across_px * (12.0 / width_m)))
        crop = _seamless_x(a[:, :along_px])
        tile = Image.fromarray(np.clip(crop, 0, 255).astype(np.uint8).transpose(1, 0, 2))  # u across, v along
        tile = tile.resize((size, size), Image.LANCZOS)
        if img is n:   # transposed: tangent axes swap
            t = np.asarray(tile).copy()
            t[..., [0, 1]] = t[..., [1, 0]]
            tile = Image.fromarray(t)
        out.append(tile)
    return out[0], out[1]


def detail_mean() -> float:
    d = image("ASPHALT_04.dds")
    return float(np.asarray(d).mean() / 255) if d is not None else 1.0
