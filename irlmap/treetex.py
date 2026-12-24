"""Tree billboard atlases: 2 × 2 variants per species, painted from individually lit leaf clusters.

Each cluster gets a 3D position inside the crown, a normal and an ambient-occlusion
term, so the flat billboard reads as a lit volume (sunny upper left, dark core).
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from .textures import fbm, rgba

SUN = np.array([-0.45, 0.60, 0.66])     # x right, y up, z towards the viewer
SUN /= np.linalg.norm(SUN)


class _Canvas:
    def __init__(self, w, h, seed):
        self.w, self.h = w, h
        self.rgb = np.zeros((h, w, 3))
        self.a = np.zeros((h, w))
        self.edge = fbm((h, w), 48, 4, seed)          # ragged cluster outlines
        self.fine = fbm((h, w), 160, 3, seed + 7)      # leaf / needle texture

    def splat(self, cx, cy, rx, ry, color, ragged=0.9):
        """Ellipse in pixel space (y down) with a leafy edge; later splats cover earlier ones."""
        x0, x1 = int(max(0, cx - rx - 2)), int(min(self.w, cx + rx + 3))
        y0, y1 = int(max(0, cy - ry - 2)), int(min(self.h, cy + ry + 3))
        if x0 >= x1 or y0 >= y1:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d = ((xx + 0.5 - cx) / rx) ** 2 + ((yy + 0.5 - cy) / ry) ** 2
        e = self.edge[y0:y1, x0:x1]
        f = self.fine[y0:y1, x0:x1]
        m = d + ragged * (e - 0.5) + 0.5 * (f - 0.5) < 0.8
        tone = (0.72 + 0.56 * f) * (1.08 - 0.30 * np.clip(d, 0, 1))
        self.rgb[y0:y1, x0:x1][m] = (np.asarray(color)[None, :] * tone[m][:, None])
        self.a[y0:y1, x0:x1][m] = 1.0

    def line(self, x0, y0, x1, y1, w0, w1, color):
        """Tapered stroke (trunk, branches) in pixel space."""
        n = int(max(abs(x1 - x0), abs(y1 - y0)) / 1.5) + 2
        for t in np.linspace(0, 1, n):
            r = w0 + (w1 - w0) * t
            self.splat(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, r, r, color, ragged=0.15)

    def image(self) -> Image.Image:
        # Bleed the mean crown colour into transparent texels so mip levels have no dark fringe.
        inside = self.a > 0
        fill = self.rgb[inside].mean(axis=0) if inside.any() else np.zeros(3)
        rgb = np.where(inside[..., None], self.rgb, fill[None, None, :])
        return rgba(np.dstack([np.clip(rgb, 0, 1), self.a]))


def _shade(n, ao, base, rng):
    lam = max(0.0, float(np.dot(n, SUN)))
    light = (0.30 + 0.80 * lam) * ao
    col = np.asarray(base) * light
    col = col + np.array([0.05, 0.06, -0.01]) * lam * ao          # warm sunlit tips
    return np.clip(col * rng.uniform(0.92, 1.08, 3), 0, 1)


def conifer(seed: int, w=512, h=1024) -> Image.Image:
    rng = np.random.default_rng(seed)
    c = _Canvas(w, h, seed)
    base = np.array([0.10, 0.21, 0.12]) * rng.uniform(0.85, 1.12) + rng.uniform(-0.015, 0.015, 3)
    crown_base = rng.uniform(0.05, 0.16)
    R = rng.uniform(0.38, 0.47)
    tiers = int(rng.integers(22, 30))
    px = lambda x, y: ((0.5 + x) * w, (1.0 - y) * h)

    bark = np.array([0.27, 0.19, 0.13])
    c.line(*px(0, 0.0), *px(0, 0.97), 0.022 * w, 0.004 * w, bark)

    clusters = []
    for k in range(tiers):
        f = k / tiers
        yt = crown_base + (0.98 - crown_base) * f ** 0.9
        r = R * (1 - f) ** 0.88 + 0.025
        nb = int(rng.integers(6, 10))
        a0 = rng.uniform(0, 2 * np.pi)
        for j in range(nb):
            a = a0 + j * 2 * np.pi / nb + rng.normal(0, 0.18)
            if rng.random() < 0.12:          # missing branches leave gaps
                continue
            reach = r * rng.uniform(0.7, 1.08)
            steps = max(2, int(reach * 40))
            droop = rng.uniform(0.12, 0.38)
            for t in np.linspace(0.15, 1.0, steps):
                x, z = np.cos(a) * reach * t, np.sin(a) * reach * t
                y = yt - droop * reach * t ** 1.6 * 0.45
                n = np.array([np.cos(a), 0.55 + 0.35 * t, np.sin(a)])
                n /= np.linalg.norm(n)
                ao = (0.50 + 0.50 * t) * (0.80 + 0.25 * f)
                size = (0.024 + 0.034 * min(r, 0.3) * (1.1 - 0.4 * t)) * rng.uniform(0.8, 1.2)
                clusters.append((z, x, y, size, _shade(n, ao, base, rng)))
    for z, x, y, s, col in sorted(clusters, key=lambda q: q[0]):
        cx, cy = px(x, y)
        c.splat(cx, cy, s * w * 1.3, s * w * 0.62, col)
    return c.image()


def broadleaf(seed: int, w=512, h=512) -> Image.Image:
    rng = np.random.default_rng(seed)
    c = _Canvas(w, h, seed)
    base = np.array([0.20, 0.31, 0.11]) * rng.uniform(0.85, 1.12) + rng.uniform(-0.02, 0.02, 3)
    cx0, cy0 = rng.uniform(-0.03, 0.03), rng.uniform(0.55, 0.60)
    rx, ry = rng.uniform(0.38, 0.45), rng.uniform(0.33, 0.40)
    lobes = [(cx0 + rng.uniform(-0.18, 0.18), cy0 + rng.uniform(-0.10, 0.16), rng.uniform(0.55, 0.8))
             for _ in range(int(rng.integers(3, 6)))]
    px = lambda x, y: ((0.5 + x) * w, (1.0 - y) * h)

    bark = np.array([0.30, 0.25, 0.20])
    top = cy0 - ry * 0.2
    c.line(*px(0, 0.0), *px(rng.uniform(-0.02, 0.02), top), 0.040 * w, 0.020 * w, bark)
    for _ in range(int(rng.integers(3, 6))):
        a = rng.uniform(-1.1, 1.1)
        y0 = rng.uniform(0.30, top)
        c.line(*px(0, y0), *px(np.sin(a) * rx * 0.8, y0 + np.cos(a) * ry * 0.7), 0.012 * w, 0.004 * w, bark)

    clusters = []
    for _ in range(520):
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        u = rng.random() ** 0.35                       # bias towards the crown surface
        lx, ly, ls = lobes[int(rng.integers(len(lobes)))] if rng.random() < 0.55 else (cx0, cy0, 1.0)
        x, y, z = lx + d[0] * rx * u * ls, ly + d[1] * ry * u * ls, d[2] * rx * u * ls
        y = min(y, 0.88)
        n = d + np.array([0, 0.25, 0])
        n /= np.linalg.norm(n)
        ao = (0.42 + 0.58 * u) * (0.78 + 0.22 * (d[1] + 1) / 2)
        clusters.append((z, x, y, rng.uniform(0.045, 0.078), _shade(n, ao, base, rng)))
    for z, x, y, s, col in sorted(clusters, key=lambda q: q[0]):
        cx, cy = px(x, y)
        c.splat(cx, cy, s * w, s * w * 0.85, col)
    return c.image()


def atlas(kind: int, seed: int = 5) -> Image.Image:
    """2 × 2 atlas of variants: kind 0 conifer (1024×2048), 1 broadleaf (1024×1024)."""
    make = conifer if kind == 0 else broadleaf
    tiles = [make(seed * 10 + k) for k in range(4)]
    tw, th = tiles[0].size
    out = Image.new("RGBA", (tw * 2, th * 2))
    for k, t in enumerate(tiles):
        out.paste(t, ((k % 2) * tw, (k // 2) * th))
    return out


# -- cards for 3D trees ----------------------------------------------------------------
# A 3D tree is built from many small cards (one per branch or leaf cluster) arranged in space,
# so it has real volume and parallax. Atlas: left half two conifer branches (u = from the trunk
# to the tip), right half 2 x 2 broadleaf clusters.

def _branch(seed: int, w=1024, h=512) -> Image.Image:
    """A spruce bough seen from above: a dense, ragged mass of needle tufts that widens from the
    trunk (u = 0) to a rounded tip, lit from the upper side. Not a single frond: the card is mostly
    covered, so a whorl of them reads as a solid layer of the crown."""
    rng = np.random.default_rng(seed)
    c = _Canvas(w, h, seed)
    base = np.array([0.12, 0.25, 0.13]) * rng.uniform(0.9, 1.1)
    cy = h * 0.5
    tufts = []
    for _ in range(900):
        u = rng.random() ** 0.8
        half = (0.16 + 0.80 * np.sin(np.pi * min(u * 0.92, 0.92)) ** 0.7) * h * 0.47
        v = rng.uniform(-1, 1)
        x, y = u * w * 0.98, cy + v * half
        light = 0.70 + 0.45 * (1 - abs(v)) * (0.6 + 0.4 * u) + (0.18 if v < 0 else -0.05)
        tufts.append((abs(v), x, y, light))
    for av, x, y, light in sorted(tufts, key=lambda q: -q[0]):   # centre tufts on top
        col = base * np.clip(light * rng.uniform(0.88, 1.12), 0.45, 1.4)
        c.splat(x, y, rng.uniform(18, 30), rng.uniform(10, 18), col)
    return c.image()


def _cluster(seed: int, s=512) -> Image.Image:
    rng = np.random.default_rng(seed)
    c = _Canvas(s, s, seed)
    base = np.array([0.27, 0.40, 0.14]) * rng.uniform(0.88, 1.1)
    pts = []
    for _ in range(420):
        r = rng.random() ** 0.45 * 0.44
        a = rng.uniform(0, 2 * np.pi)
        x, y = 0.5 + np.cos(a) * r, 0.5 + np.sin(a) * r * 0.9
        light = 0.75 + 0.50 * (0.5 - (y - 0.5)) * (1.1 - r) + 0.20 * (0.5 - x) * (1 - r)
        pts.append((r, x, y, light))
    for r, x, y, light in sorted(pts, key=lambda q: -q[0]):   # inner clusters drawn last (on top)
        col = base * np.clip(light * rng.uniform(0.85, 1.15), 0.55, 1.45)
        col = col + np.array([0.03, 0.02, -0.02]) * rng.random()   # some leaves catch more sun
        c.splat(x * s, y * s, rng.uniform(14, 24), rng.uniform(11, 19), col)
    return c.image()


def card_atlas(seed: int = 9) -> Image.Image:
    """2048 x 1024: [branch 0 / branch 1 | clusters 2 x 2]."""
    out = Image.new("RGBA", (2048, 1024))
    out.paste(_branch(seed), (0, 0))
    out.paste(_branch(seed + 1), (0, 512))
    for k in range(4):
        out.paste(_cluster(seed + 10 + k), (1024 + (k % 2) * 512, (k // 2) * 512))
    return out


def bark_texture(size=256, seed=4) -> Image.Image:
    from .textures import rgb
    n = fbm((size, size), 6, 4, seed, aspect=6.0)
    return rgb(np.array([0.27, 0.21, 0.16])[None, None, :] * (0.7 + 0.5 * n[..., None]))
