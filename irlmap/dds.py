"""DDS texture encoding: BC1/DXT1 (opaque), BC3/DXT5 (smooth alpha) and uncompressed BGRA, with mipmaps."""

from __future__ import annotations

import struct

import numpy as np
from PIL import Image

from . import native

DDSD_CAPS, DDSD_HEIGHT, DDSD_WIDTH, DDSD_PITCH = 0x1, 0x2, 0x4, 0x8
DDSD_PIXELFORMAT, DDSD_MIPMAPCOUNT, DDSD_LINEARSIZE = 0x1000, 0x20000, 0x80000
DDPF_ALPHAPIXELS, DDPF_FOURCC, DDPF_RGB = 0x1, 0x4, 0x40
DDSCAPS_COMPLEX, DDSCAPS_TEXTURE, DDSCAPS_MIPMAP = 0x8, 0x1000, 0x400000


def _header(w, h, mips, pixfmt: bytes, linear: int, pitch: bool):
    flags = DDSD_CAPS | DDSD_HEIGHT | DDSD_WIDTH | DDSD_PIXELFORMAT | DDSD_MIPMAPCOUNT
    flags |= DDSD_PITCH if pitch else DDSD_LINEARSIZE
    caps = DDSCAPS_TEXTURE | (DDSCAPS_MIPMAP | DDSCAPS_COMPLEX if mips > 1 else 0)
    return (b"DDS " + struct.pack("<7I", 124, flags, h, w, linear, 0, mips) + b"\0" * 44
            + pixfmt + struct.pack("<5I", caps, 0, 0, 0, 0))


def _half(img: Image.Image, size, cutout: bool) -> Image.Image:
    """Half-size mip. PIL multiplies RGBA colours by alpha while resizing: where alpha is 0 (all plain
    asphalt: alpha is the detail mask there) the colour came out BLACK, roads went dark with distance."""
    if img.mode != "RGBA":
        return img.resize(size, Image.BOX)
    r, g, b, a = (c.resize(size, Image.BOX) for c in img.split())
    plain = Image.merge("RGBA", (r, g, b, a))
    if not cutout:
        return plain
    # cut-out foliage: colour of the visible texels only (no dark fringe), plain mean where none is
    seen = np.asarray(img.resize(size, Image.BOX)).copy()
    none = seen[..., 3] == 0
    seen[none] = np.asarray(plain)[none]
    return Image.fromarray(seen, "RGBA")


def _mip_chain(img: Image.Image, min_size=4, cutout=False):
    levels = [img]
    while min(levels[-1].size) > min_size:
        w, h = levels[-1].size
        levels.append(_half(levels[-1], (max(1, w // 2), max(1, h // 2)), cutout))
    return levels


def _rgb565(c):
    c = np.clip(np.round(c), 0, 255).astype(np.uint32)
    return ((c[..., 0] >> 3) << 11) | ((c[..., 1] >> 2) << 5) | (c[..., 2] >> 3)


def _unpack565(v):
    r = (v >> 11) & 31
    g = (v >> 5) & 63
    b = v & 31
    return np.stack([(r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)], -1).astype(np.float32)


def bc1_blocks(rgb: np.ndarray) -> bytes:
    """Encode an (H, W, 3) uint8 image (H, W multiples of 4) to BC1 blocks."""
    if native.lib is not None:
        return native.bc1(rgb)
    h, w, _ = rgb.shape
    px = rgb.reshape(h // 4, 4, w // 4, 4, 3).transpose(0, 2, 1, 3, 4).reshape(-1, 16, 3).astype(np.float32)
    mean = px.mean(axis=1, keepdims=True)
    d = px - mean
    cov = np.einsum("bki,bkj->bij", d, d)
    axis = np.ones((len(px), 3), np.float32)
    for _ in range(4):  # power iteration for the principal colour axis
        axis = np.einsum("bij,bj->bi", cov, axis)
        axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-6)
    proj = np.einsum("bki,bi->bk", d, axis)
    lo, hi = proj.min(axis=1), proj.max(axis=1)
    inset = (hi - lo) / 32
    c0 = mean[:, 0] + axis * (hi - inset)[:, None]
    c1 = mean[:, 0] + axis * (lo + inset)[:, None]
    q0, q1 = _rgb565(c0), _rgb565(c1)
    swap = q0 < q1
    q0, q1 = np.where(swap, q1, q0), np.where(swap, q0, q1)
    e0, e1 = _unpack565(q0), _unpack565(q1)
    pal = np.stack([e0, e1, (2 * e0 + e1) / 3, (e0 + 2 * e1) / 3], 1)        # (b, 4, 3)
    dist = ((px[:, :, None, :] - pal[:, None, :, :]) ** 2).sum(-1)          # (b, 16, 4)
    idx = dist.argmin(-1).astype(np.uint32)
    idx[q0 == q1] = 0
    bits = (idx << (2 * np.arange(16, dtype=np.uint32))).sum(axis=1, dtype=np.uint64).astype(np.uint32)
    out = np.zeros(len(px), dtype=[("c0", "<u2"), ("c1", "<u2"), ("i", "<u4")])
    out["c0"], out["c1"], out["i"] = q0, q1, bits
    return out.tobytes()


def encode_dxt1(img: Image.Image) -> bytes:
    img = img.convert("RGB")
    w, h = img.size
    assert w % 4 == 0 and h % 4 == 0, "DXT1 needs sizes divisible by 4"
    levels = _mip_chain(img)
    body = b"".join(bc1_blocks(_pad4(np.asarray(l))) for l in levels)
    pf = struct.pack("<2I", 32, DDPF_FOURCC) + b"DXT1" + struct.pack("<5I", 0, 0, 0, 0, 0)
    return _header(w, h, len(levels), pf, (w // 4) * (h // 4) * 8, pitch=False) + body


def bc3_alpha_blocks(alpha: np.ndarray) -> bytes:
    """Encode an (H, W) uint8 alpha plane to BC3 alpha blocks (8-value interpolation mode)."""
    h, w = alpha.shape
    px = alpha.reshape(h // 4, 4, w // 4, 4).transpose(0, 2, 1, 3).reshape(-1, 16).astype(np.float32)
    a0, a1 = px.max(axis=1), px.min(axis=1)
    pal = np.stack([a0, a1] + [((7 - k) * a0 + k * a1) / 7 for k in range(1, 7)], 1)   # a0 > a1 mode
    idx = np.abs(px[:, :, None] - pal[:, None, :]).argmin(-1).astype(np.uint64)
    idx[a0 == a1] = 0
    bits = (idx << (3 * np.arange(16, dtype=np.uint64))).sum(axis=1, dtype=np.uint64)
    out = np.zeros((len(px), 8), np.uint8)
    out[:, 0], out[:, 1] = a0.astype(np.uint8), a1.astype(np.uint8)
    for k in range(6):
        out[:, 2 + k] = ((bits >> np.uint64(8 * k)) & np.uint64(255)).astype(np.uint8)
    return out


def encode_dxt5(img: Image.Image) -> bytes:
    """BC3: colour like DXT1 plus an interpolated alpha channel (detail masks, smooth blends)."""
    img = img.convert("RGBA")
    w, h = img.size
    assert w % 4 == 0 and h % 4 == 0, "DXT5 needs sizes divisible by 4"
    levels = _mip_chain(img)
    body = []
    for lv in levels:
        a = _pad4(np.asarray(lv))
        alpha = bc3_alpha_blocks(a[..., 3])
        color = np.frombuffer(bc1_blocks(np.ascontiguousarray(a[..., :3])), np.uint8).reshape(-1, 8)
        body.append(np.concatenate([alpha, color], axis=1).tobytes())
    pf = struct.pack("<2I", 32, DDPF_FOURCC) + b"DXT5" + struct.pack("<5I", 0, 0, 0, 0, 0)
    return _header(w, h, len(levels), pf, (w // 4) * (h // 4) * 16, pitch=False) + b"".join(body)


def _keep_coverage(levels, ref):
    """Rescale alpha per mip so the alpha-tested area stays as large as in the top level
    (otherwise alpha-tested foliage thins out and disappears with distance)."""
    target = (np.asarray(levels[0])[..., 3] >= ref).mean()
    out = [levels[0]]
    for lv in levels[1:]:
        a = np.asarray(lv).astype(np.float32)
        lo, hi = 1.0, 16.0
        for _ in range(14):
            s = (lo + hi) / 2
            if (np.clip(a[..., 3] * s, 0, 255) >= ref).mean() < target:
                lo = s
            else:
                hi = s
        a[..., 3] = np.clip(a[..., 3] * hi, 0, 255)
        out.append(Image.fromarray(a.astype(np.uint8), "RGBA"))
    return out


def encode_bgra(img: Image.Image, alpha_ref: int | None = None) -> bytes:
    """Uncompressed BGRA with mips; alpha_ref (0-255) preserves alpha-test coverage in the mips."""
    img = img.convert("RGBA")
    w, h = img.size
    levels = _mip_chain(img, min_size=1, cutout=alpha_ref is not None)
    if alpha_ref is not None:
        levels = _keep_coverage(levels, alpha_ref)
    body = b"".join(np.asarray(l)[..., [2, 1, 0, 3]].tobytes() for l in levels)
    pf = struct.pack("<2I", 32, DDPF_RGB | DDPF_ALPHAPIXELS) + b"\0\0\0\0" + struct.pack(
        "<5I", 32, 0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000)
    return _header(w, h, len(levels), pf, w * 4, pitch=True) + body


def _pad4(a: np.ndarray) -> np.ndarray:
    h, w = a.shape[:2]
    ph, pw = (-h) % 4, (-w) % 4
    return np.pad(a, ((0, ph), (0, pw), (0, 0)), mode="edge") if ph or pw else a


def decode_dxt1_top(data: bytes) -> np.ndarray:
    """Decode the top mip level (used by tests to check the encoder)."""
    h, w = struct.unpack_from("<2I", data, 12)
    nb = (w // 4) * (h // 4)
    blk = np.frombuffer(data, dtype=[("c0", "<u2"), ("c1", "<u2"), ("i", "<u4")], count=nb, offset=128)
    e0, e1 = _unpack565(blk["c0"].astype(np.uint32)), _unpack565(blk["c1"].astype(np.uint32))
    pal = np.stack([e0, e1, (2 * e0 + e1) / 3, (e0 + 2 * e1) / 3], 1)
    idx = (blk["i"][:, None] >> (2 * np.arange(16, dtype=np.uint32))) & 3
    px = np.take_along_axis(pal, idx[..., None].astype(np.int64), axis=1)
    return px.reshape(h // 4, w // 4, 4, 4, 3).transpose(0, 2, 1, 3, 4).reshape(h, w, 3).astype(np.uint8)
