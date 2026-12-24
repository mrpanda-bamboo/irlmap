"""Builds the start/finish gantries the in-game timer (irlmap_hud) loads at the course lines.

    py tools/make_arch.py

Writes irlmap/acapp/irlmap_hud/arches/<start|finish>_<width>.kn5: an inflatable race arch (one round
tube, 0.8 m thick, rounded corners, smooth shading with a nylon sheen) standing beside the road on
black ballast bags, Swiss red with white piping, START / ZIEL lettering and Swiss crosses printed on
both faces of the top; the finish arch carries a chequered band over its crown and down the legs. One file per clear width (the HUD picks the smallest that fits the
road). Model frame: origin on the road centre, X across the road, Y up, Z along the road. Text is on
both faces and reads correctly from either side, so the sign of the driving direction does not matter.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from irlmap import dds                      # noqa: E402
from irlmap.export import kn5               # noqa: E402

OUT = ROOT / "irlmap" / "acapp" / "irlmap_hud" / "arches"
WIDTHS = (8, 10, 12, 14, 16, 18, 20, 24)    # clear width between the posts (m)
RED = (213, 43, 30)
POST = 0.45                                 # post section (m)
BANNER_Z = (5.0, 6.6)                       # banner bottom / top above the road (m)
BANNER_D = 0.35
FOOT = -1.5                                 # posts reach below the road (slopes, banking)
TEX_W, TEX_H = 2048, 256
FONT = Path("C:/Windows/Fonts/arialbd.ttf")


def _cross(d: ImageDraw.ImageDraw, cx, cy, s):
    """Swiss cross: arms 1/6 thick, 7/6 ... of the square side s."""
    a, b = s * 0.2, s * 0.6 / 2 + s * 0.04
    d.rectangle([cx - a / 2, cy - b, cx + a / 2, cy + b], fill="white")
    d.rectangle([cx - b, cy - a / 2, cx + b, cy + a / 2], fill="white")


def banner_texture(text: str, width_m: float, chequer: bool) -> Image.Image:
    """Rendered at the banner's real aspect, then squeezed to TEX_W x TEX_H (the UVs stretch it back)."""
    h = 400
    w = int(round(h * width_m / (BANNER_Z[1] - BANNER_Z[0])))
    img = Image.new("RGB", (w, h), RED)
    d = ImageDraw.Draw(img)
    if chequer:
        sq = h // 10
        for row in (0, 1, 8, 9):
            for k in range(0, w // sq + 1):
                if (k + row) % 2 == 0:
                    d.rectangle([k * sq, row * sq, k * sq + sq - 1, row * sq + sq - 1], fill="white")
                else:
                    d.rectangle([k * sq, row * sq, k * sq + sq - 1, row * sq + sq - 1], fill=(20, 20, 20))
    else:
        d.rectangle([0, 0, w - 1, h - 1], outline="white", width=h // 28)
    font = ImageFont.truetype(str(FONT), int(h * (0.5 if chequer else 0.62)))
    box = d.textbbox((0, 0), text, font=font)
    tw, th = box[2] - box[0], box[3] - box[1]
    d.text(((w - tw) / 2 - box[0], (h - th) / 2 - box[1]), text, font=font, fill="white")
    s = h * (0.42 if chequer else 0.56)
    for cx in (h * 0.55, w - h * 0.55):
        if (w - tw) / 2 > h * 1.05:          # only when the lettering leaves room
            d.rectangle([cx - s / 2, h / 2 - s / 2, cx + s / 2, h / 2 + s / 2], fill=RED)
            _cross(d, cx, h / 2, s)
    return img.resize((TEX_W, TEX_H), Image.LANCZOS)


def post_texture() -> Image.Image:
    """White post with red bands (0.5 m each in the top 2 m), v along the height."""
    img = Image.new("RGB", (64, 512), (236, 236, 232))
    d = ImageDraw.Draw(img)
    for k in range(0, 512, 64):
        d.rectangle([0, k, 63, k + 31], fill=RED)
    return img


class Quads:
    def __init__(self):
        self.pos, self.nrm, self.uv, self.idx = [], [], [], []

    def quad(self, p, n, uv):
        """p: 4 corners counter-clockwise seen from the side n points to (AC frame)."""
        a, b, c = (np.asarray(q, float) for q in p[:3])
        if np.dot(np.cross(b - a, c - a), n) < 0:      # AC: front faces wind counter-clockwise
            p, uv = p[::-1], uv[::-1]
        base = len(self.pos)
        self.pos += [tuple(q) for q in p]
        self.nrm += [tuple(n)] * 4
        self.uv += [tuple(t) for t in uv]
        self.idx += [base, base + 1, base + 2, base, base + 2, base + 3]

    def box(self, x0, x1, y0, y1, z0, z1, uv_side=None):
        """Axis-aligned box; uv_side(face) -> 4 uvs or None for a plain 0..1 map."""
        c = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
             (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
        faces = {"-z": ([0, 1, 2, 3], (0, 0, -1)), "+z": ([5, 4, 7, 6], (0, 0, 1)),
                 "-x": ([4, 0, 3, 7], (-1, 0, 0)), "+x": ([1, 5, 6, 2], (1, 0, 0)),
                 "+y": ([3, 2, 6, 7], (0, 1, 0)), "-y": ([4, 5, 1, 0], (0, -1, 0))}
        for name, (ids, n) in faces.items():
            uv = (uv_side(name) if uv_side else None) or [(0, 1), (1, 1), (1, 0), (0, 0)]
            self.quad([c[i] for i in ids], n, uv)

    def node(self, name, mat):
        return kn5.mesh_node(name, self.pos, self.nrm, self.uv, np.asarray(self.idx).reshape(-1, 3), mat)


TUBE_R = 0.8                                # inflatable tube radius (m)
CLEAR_H = 5.2                               # clear height under the top beam (m)
CORNER_R = 1.6                              # centre-line radius of the rounded top corners (m)
LEG_FOOT = -0.6                             # the tube reaches below the road (slopes, banking)
RING = 32                                   # vertices around the tube
PX_M = 110                                  # texture pixels per metre while drawing


def _centre_line(width):
    """Centre line of the tube from the left foot over the top to the right foot (x across, y up):
    points every ~0.25 m, plus the cumulative length."""
    xl = width / 2 + TUBE_R
    yt = CLEAR_H + TUBE_R
    pts = []
    for y in np.linspace(LEG_FOOT, yt - CORNER_R, 24):
        pts.append((-xl, y))
    for a in np.linspace(np.pi, np.pi / 2, 14)[1:]:
        pts.append((-xl + CORNER_R + CORNER_R * np.cos(a), yt - CORNER_R + CORNER_R * np.sin(a)))
    for x in np.linspace(-xl + CORNER_R, xl - CORNER_R, max(8, int(width * 3)))[1:]:
        pts.append((x, yt))
    for a in np.linspace(np.pi / 2, 0, 14)[1:]:
        pts.append((xl - CORNER_R + CORNER_R * np.cos(a), yt - CORNER_R + CORNER_R * np.sin(a)))
    for y in np.linspace(yt - CORNER_R, LEG_FOOT, 24)[1:]:
        pts.append((xl, y))
    pts = np.array(pts)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    return pts, s


def tube_texture(text, width, chequer):
    """u = along the centre line (whole tube), v = around it: v 0 = outside crown, 0.25 = the +Z face,
    0.5 = inside, 0.75 = the -Z face (text there is drawn turned by 180 degrees so it reads upright)."""
    pts, s = _centre_line(width)
    L, C = s[-1], 2 * np.pi * TUBE_R
    W, H = int(L * PX_M), int(C * PX_M)
    img = Image.new("RGB", (W, H), RED)
    d = ImageDraw.Draw(img)
    # white piping along both sides of each face
    for vc in (0.25, 0.75):
        for off in (-0.2, 0.2):
            y = (vc + off) * H
            d.rectangle([0, y - 0.035 * PX_M, W, y + 0.035 * PX_M], fill=(245, 245, 245))
    if chequer:   # chequered band over the outside crown, all along the arch
        sq = int(0.28 * PX_M)
        for row, y0 in enumerate(range(int(-1.5 * sq), int(1.5 * sq), sq)):
            for k in range(0, W // sq + 1):
                c = (245, 245, 245) if (k + row) % 2 == 0 else (18, 18, 18)
                for yy in (y0 % H, (y0 + H) % H):
                    d.rectangle([k * sq, yy, k * sq + sq - 1, yy + sq - 1], fill=c)
    # the top straight: lettering + crosses, centred on the middle of the tube
    top0 = s[np.argmax(pts[:, 1] >= pts[:, 1].max() - 1e-6)]
    top1 = L - top0
    span = (top1 - top0) * PX_M
    face_h = int(0.34 * H)                       # between the piping lines
    panel = Image.new("RGB", (int(span), face_h), RED)
    pd = ImageDraw.Draw(panel)
    font = ImageFont.truetype(str(FONT), int(face_h * 0.78))
    box = pd.textbbox((0, 0), text, font=font)
    tw, th = box[2] - box[0], box[3] - box[1]
    pd.text(((span - tw) / 2 - box[0], (face_h - th) / 2 - box[1]), text, font=font, fill="white")
    cs = face_h * 0.7
    gap = (span - tw) / 2
    if gap > cs * 1.6:
        for cx in (gap / 2, span - gap / 2):
            pd.rectangle([cx - cs / 2, face_h / 2 - cs / 2, cx + cs / 2, face_h / 2 + cs / 2], fill="white")
            pd.rectangle([cx - cs * 0.42, face_h / 2 - cs * 0.42, cx + cs * 0.42, face_h / 2 + cs * 0.42], fill=RED)
            _cross(pd, cx, face_h / 2, cs * 0.84)
    x0 = int(top0 * PX_M)
    img.paste(panel, (x0, int(0.25 * H - face_h / 2)))
    img.paste(panel.rotate(180), (x0, int(0.75 * H - face_h / 2)))
    # legs: a white Swiss cross at eye height on both faces, upright for someone standing beside it
    for foot_s, sgn in ((0.0, 1), (L, -1)):
        u = foot_s + sgn * (2.6 - LEG_FOOT)
        for vc in (0.25, 0.75):
            sq = 0.9 * PX_M
            cx, cy = u * PX_M, vc * H
            d.rectangle([cx - sq / 2, cy - sq / 2, cx + sq / 2, cy + sq / 2], fill="white")
            d.rectangle([cx - sq * 0.42, cy - sq * 0.42, cx + sq * 0.42, cy + sq * 0.42], fill=RED)
            _cross(d, cx, cy, sq * 0.84)
    return img.resize((4096, 512), Image.LANCZOS)


def tube_mesh(width):
    pts, s = _centre_line(width)
    L = s[-1]
    t = np.gradient(pts, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    out_ = np.column_stack([-t[:, 1], t[:, 0]])          # in-plane normal, pointing outward/up
    pos, nrm, uv, idx = [], [], [], []
    for k in range(len(pts)):
        n1 = np.array([out_[k, 0], out_[k, 1], 0.0])
        n2 = np.array([0.0, 0.0, 1.0])
        for j in range(RING + 1):
            th = 2 * np.pi * j / RING
            n = np.cos(th) * n1 + np.sin(th) * n2
            pos.append(tuple(np.array([pts[k, 0], pts[k, 1], 0.0]) + TUBE_R * n))
            nrm.append(tuple(n))
            uv.append((s[k] / L, j / RING))
    for k in range(len(pts) - 1):
        for j in range(RING):
            a = k * (RING + 1) + j
            b, c, e = a + 1, a + RING + 1, a + RING + 2
            idx += [(a, c, b), (b, c, e)]
    return pos, nrm, uv, idx


def _orient(pos, nrm, idx):
    """Wind every triangle counter-clockwise seen from its normal side (AC front faces)."""
    P, N = np.asarray(pos), np.asarray(nrm)
    out = []
    for a, b, c in idx:
        fn = np.cross(P[b] - P[a], P[c] - P[a])
        out.append((a, b, c) if np.dot(fn, N[a] + N[b] + N[c]) > 0 else (a, c, b))
    return out


def arch(kind: str, width: float, path: Path):
    text, chequer = ("START", False) if kind == "start" else ("ZIEL", True)
    w = kn5.Writer()
    w.texture("arch_tube.dds", dds.encode_dxt1(tube_texture(text, width, chequer)))
    w.texture("arch_bag.dds", dds.encode_dxt1(Image.new("RGB", (8, 8), (26, 26, 28))))
    nylon = {"ksAmbient": 0.42, "ksDiffuse": 0.45, "ksSpecular": 0.32, "ksSpecularEXP": 28.0,
             "ksEmissive": (0.0, 0.0, 0.0), "ksAlphaRef": 0.0}
    bag = {**nylon, "ksSpecular": 0.12, "ksSpecularEXP": 12.0}
    m_tube = w.material(kn5.Material("arch_tube", "ksPerPixel", nylon, {"txDiffuse": "arch_tube.dds"}))
    m_bag = w.material(kn5.Material("arch_bag", "ksPerPixel", bag, {"txDiffuse": "arch_bag.dds"}))
    pos, nrm, uv, idx = tube_mesh(width)
    tube = kn5.mesh_node("irlmap_arch_tube", pos, nrm, uv, np.asarray(_orient(pos, nrm, idx)), m_tube)
    bags = Quads()   # ballast bags at both feet, outside the clear width
    xl = width / 2 + TUBE_R
    for sx in (-1, 1):
        for dz in (-1, 1):
            cx, cz = sx * (xl + 0.15), dz * (TUBE_R + 0.45)
            bags.box(cx - 0.55, cx + 0.55, -0.4, 0.38, cz - 0.4, cz + 0.4)
        bags.box(sx * xl - 1.05, sx * xl + 1.05, -0.4, 0.12, -TUBE_R - 0.95, TUBE_R + 0.95)   # base sheet
    w.root.children = [tube, bags.node("irlmap_arch_bags", m_bag)]
    w.write(path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for kind in ("start", "finish"):
        for wd in WIDTHS:
            arch(kind, float(wd), OUT / f"{kind}_{wd}.kn5")
    print(f"{2 * len(WIDTHS)} arches in {OUT}")


if __name__ == "__main__":
    main()
