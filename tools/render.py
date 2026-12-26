"""Pictures of a finished track on the CPU: real meshes, textures, sun and shadows, about 2 s per picture.
No game, no graphics card.

usage: py tools/render.py <track> <out.jpg> spot [spot ...] [w=960] [h=540]
spot:  "x,y,heading[,pitch[,height[,fov]]]"   x east, y north, heading compass degrees (0 = north), pitch - = down,
       height above the surface below (default 1.3; > 30 = absolute z)
   or  "top:x,y,size"                         straight down on size metres
   or  "at:x,y[,dist]"                        looks at the place from dist (default 14) metres, four directions
All pictures go on one sheet (out.jpg), labelled."""

from __future__ import annotations

import struct
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))

from trackray import DRIVE, SEEN, Track  # noqa: E402

SUN = np.array([-0.45, -0.55, 0.70]) / np.linalg.norm([-0.45, -0.55, 0.70])


class Tex:
    """Samples a DDS (BC1, BC3, 32 bit) or any PIL image at the right mip level, only the texels needed."""

    def __init__(self, blob):
        self.kind = "none"
        if blob[:4] == b"DDS ":
            self.h, self.w = struct.unpack_from("<2I", blob, 12)
            mips = max(1, struct.unpack_from("<I", blob, 28)[0])
            four = blob[84:88]
            self.kind = {b"DXT1": "bc1", b"DXT5": "bc3"}.get(four, "raw")
            self.b = np.frombuffer(blob, np.uint8)
            self.off, o, w, h = [], 128, self.w, self.h
            for _ in range(mips):
                size = w * h * 4 if self.kind == "raw" else ((w + 3) // 4) * ((h + 3) // 4) * (8 if self.kind == "bc1" else 16)
                if o + size > len(blob):
                    break
                self.off.append((o, w, h))
                o, w, h = o + size, max(1, w // 2), max(1, h // 2)
        else:
            import io
            try:
                im = Image.open(io.BytesIO(blob)).convert("RGBA")
            except Exception:
                return
            self.kind, self.w, self.h = "raw", im.width, im.height
            self.b = np.asarray(im)[..., [2, 1, 0, 3]].reshape(-1)
            self.off = [(0, self.w, self.h)]

    def _texel(self, m, x, y):
        o, w, h = self.off[m]
        x, y = x % w, y % h
        if self.kind == "raw":
            k = o + (y * w + x) * 4
            return np.stack([self.b[k + 2], self.b[k + 1], self.b[k], self.b[k + 3]], 1).astype(np.float32)
        s = 8 if self.kind == "bc1" else 16
        k = o + ((y // 4) * ((w + 3) // 4) + x // 4) * s
        at = (y % 4) * 4 + x % 4
        c = k + s - 8
        g = [self.b[c + i].astype(np.uint32) for i in range(8)]
        c0, c1 = g[0] | g[1] << 8, g[2] | g[3] << 8
        bits = g[4] | g[5] << 8 | g[6] << 16 | g[7] << 24
        i = (bits >> (2 * at).astype(np.uint32)) & 3

        def rgb(v):
            return np.stack([(v >> 11) * 255 / 31, (v >> 5 & 63) * 255 / 63, (v & 31) * 255 / 31], 1)
        a, b = rgb(c0), rgb(c1)
        four = ((c0 > c1) | (self.kind == "bc3"))[:, None]
        p = [a, b, np.where(four, (2 * a + b) / 3, (a + b) / 2), np.where(four, (a + 2 * b) / 3, 0)]
        out = np.empty((len(x), 4), np.float32)
        out[:, :3] = np.choose(i[:, None], p)
        out[:, 3] = 255
        if self.kind == "bc3":
            a0, a1 = self.b[k].astype(float), self.b[k + 1].astype(float)
            bits = sum(self.b[k + 2 + j].astype(np.uint64) << np.uint64(8 * j) for j in range(6))
            q = ((bits >> (3 * at).astype(np.uint64)) & np.uint64(7)).astype(int)
            e = np.where(a0 > a1, ((8 - q) * a0 + (q - 1) * a1) / 7,
                         np.where(q == 6, 0, np.where(q == 7, 255, ((6 - q) * a0 + (q - 1) * a1) / 5)))
            out[:, 3] = np.where(q == 0, a0, np.where(q == 1, a1, e))
        return out

    def sample(self, uv, foot):
        """uv (n, 2), foot: size of a pixel in uv units -> RGBA 0..1 (bilinear)."""
        n = len(uv)
        if self.kind == "none":
            return np.full((n, 4), 0.5, np.float32)
        lod = np.clip(np.log2(np.maximum(foot * max(self.w, self.h), 1e-6)), 0, len(self.off) - 1)
        lv = np.round(lod).astype(int)
        out = np.empty((n, 4), np.float32)
        uv = uv - np.floor(uv)
        for m in np.unique(lv):
            k = lv == m
            _, w, h = self.off[m]
            x, y = uv[k, 0] * w - 0.5, uv[k, 1] * h - 0.5
            x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
            fx, fy = (x - x0)[:, None], (y - y0)[:, None]
            out[k] = ((self._texel(m, x0, y0) * (1 - fx) + self._texel(m, x0 + 1, y0) * fx) * (1 - fy)
                      + (self._texel(m, x0, y0 + 1) * (1 - fx) + self._texel(m, x0 + 1, y0 + 1) * fx) * fy)
        return out / 255.0

    def mean(self):
        return self.sample(np.array([[0.5, 0.5]]), np.array([1.0]))[0]


class Renderer:
    def __init__(self, track):
        self.T = Track(track, textures=True)
        self._tex, self._mat = {}, {}

    def tex(self, k, name):
        key = (k, name)
        if key not in self._tex:
            b = self.T.tex[k].get(name)
            self._tex[key] = Tex(b) if b else None
        return self._tex[key]

    def facing(self, i, d):
        """The game draws a face from its front only. (triangle to draw for a hit on i in direction d, is there one?):
        the face itself, or the one lying in the same place the other way round."""
        T = self.T
        if not hasattr(self, "_twin"):
            P = T.pos[T.idx].astype(np.float64)
            c = np.round(P.mean(axis=1) * 50).astype(np.int64)
            n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
            ln = np.linalg.norm(n, axis=1)
            self._n = n = n / np.maximum(ln, 1e-12)[:, None]
            key = (c[:, 0] * 73856093) ^ (c[:, 1] * 19349663) ^ (c[:, 2] * 83492791) ^ (np.round(ln * 200).astype(np.int64) * 2654435761)
            o = np.argsort(key, kind="stable")
            self._twin = np.full(len(P), -1)
            for k in (3, 2, 1):
                a, b = o[:-k], o[k:]
                hit = (key[a] == key[b]) & ((n[a] * n[b]).sum(axis=1) < -0.9)
                self._twin[a[hit]], self._twin[b[hit]] = b[hit], a[hit]
            both = ("glass", "leaf", "tree", "railing", "wire", "grass", "hedge")
            self._two = np.array([any(w in m[0] for w in both) for m in T.mesh])[T.of]
        away = ((self._n[i] * d).sum(axis=1) > 0) & ~self._two[i]
        j = np.where(away & (self._twin[i] >= 0), self._twin[i], i)
        return j, ~away | (self._twin[i] >= 0)

    def bary(self, i, p):
        a, b, c = (self.T.pos[self.T.idx[i]][:, k].astype(np.float64) for k in range(3))
        u, v, w = b - a, c - a, p - a
        uu, uv, vv = (u * u).sum(axis=1), (u * v).sum(axis=1), (v * v).sum(axis=1)
        wu, wv = (w * u).sum(axis=1), (w * v).sum(axis=1)
        det = np.maximum(uu * vv - uv * uv, 1e-12)
        return np.column_stack([(vv * wu - uv * wv) / det, (uu * wv - uv * wu) / det])

    def surface(self, tri, uvw, dist, pix):
        """Colour (n, 4) and normal of the hits."""
        T = self.T
        v = T.idx[tri]
        a = np.column_stack([1 - uvw.sum(axis=1), uvw])[:, :, None]
        uv = (T.uv[v] * a).sum(axis=1)
        nr = (T.nrm[v] * a).sum(axis=1)
        nr /= np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-9)
        P, Q = T.pos[v], T.uv[v]
        e, f = np.linalg.norm(P[:, 1] - P[:, 0], axis=1) + np.linalg.norm(P[:, 2] - P[:, 0], axis=1), \
            np.linalg.norm(Q[:, 1] - Q[:, 0], axis=1) + np.linalg.norm(Q[:, 2] - Q[:, 0], axis=1)
        foot = dist * pix * f / np.maximum(e, 1e-6)
        col = np.ones((len(tri), 4), np.float32) * [0.5, 0.5, 0.5, 1]
        mat = np.array([m[2] for m in T.mesh])[T.of[tri]]
        for m in np.unique(mat):
            k = np.flatnonzero(mat == m)
            M, file = T.mats[m]
            t = self.tex(file, M.textures.get("txDiffuse", ""))
            if t is not None:
                c = t.sample(uv[k], foot[k])
                d = self.tex(file, M.textures.get("txDetail", ""))
                if d is not None and "MultiMap" in M.shader:      # (the base was lifted by 1 / mean(detail))
                    c[:, :3] *= d.mean()[:3] * (1 - c[:, 3:]) + c[:, 3:]
                if not (M.alpha_tested or M.blend):
                    c[:, 3] = 1.0
                col[k] = c
            p = M.props
            em = p.get("ksEmissive")
            if em is not None and max(em[-3:]) > 0:
                col[k, :3] = np.minimum(1.0, col[k, :3] + 0.3)
        return col, nr

    def cast_through(self, o, d, tmax, pix, rounds=14):
        """First opaque hit of every ray: (hit, distance, colour, normal); cut-out texels are passed."""
        n = len(o)
        base, dist = np.zeros(n), np.full(n, np.inf)
        col, nr = np.zeros((n, 4), np.float32), np.zeros((n, 3))
        veil, glass = np.zeros((n, 3)), np.ones(n)
        left = np.arange(n)
        for _ in range(rounds):
            t, i, uv = self.T.cast(o[left] + d[left] * base[left, None], d[left], tmax - base[left], SEEN)
            h = i >= 0
            left, t, i, uv = left[h], t[h], i[h], uv[h]
            if not len(left):
                break
            j, drawn = self.facing(i, d[left])
            uv = np.where((j != i)[:, None], self.bary(j, o[left] + d[left] * (base[left] + t)[:, None]), uv)
            i = j
            c, q = self.surface(i, uv, base[left] + t, pix)
            c[~drawn, 3] = 0.0
            blend = np.array([self.T.mats[m[2]][0].blend == 1 for m in self.T.mesh])[self.T.of[i]]
            solid = np.where(blend, c[:, 3] > 0.9, c[:, 3] > 0.45)
            s = left[solid]
            dist[s], col[s], nr[s] = base[s] + t[solid], c[solid], q[solid]
            g = blend & ~solid                     # glass, frayed verges: mixed in
            veil[left[g]] += c[g, :3] * (glass[left[g]] * c[g, 3])[:, None] * 0.6
            glass[left[g]] *= 1 - c[g, 3]
            base[left] += t + 1e-3 + 2e-6 * np.abs(o[left]).max()
            left = left[~solid]
        return np.isfinite(dist), dist, col, nr, veil, glass

    def picture(self, eye, look, fov=70.0, w=960, h=540, ortho=None):
        f = np.asarray(look, float) / np.linalg.norm(look)
        r = np.cross(f, [0, 0, 1.0])
        r = np.array([1.0, 0, 0]) if np.linalg.norm(r) < 1e-6 else r / np.linalg.norm(r)
        u = np.cross(r, f)
        X, Y = np.meshgrid((np.arange(w) + 0.5) / w * 2 - 1, 1 - (np.arange(h) + 0.5) / h * 2)
        X, Y = X.ravel(), Y.ravel()
        if ortho:
            o = np.asarray(eye, float) + X[:, None] * r * ortho * w / h / 2 + Y[:, None] * u * ortho / 2
            d = np.broadcast_to(f, o.shape).copy()
            pix = ortho / h / max(eye[2], 1.0) * 0 + 1e-9
        else:
            tv = np.tan(np.radians(fov) / 2)
            d = f + X[:, None] * r * tv * w / h + Y[:, None] * u * tv
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            o = np.broadcast_to(np.asarray(eye, float), d.shape).copy()
            pix = 2 * tv / h
        hit, dist, col, nr, veil, glass = self.cast_through(o, d, 20000.0, pix)
        sky = np.array([0.42, 0.62, 0.90]) * (1 - np.clip(d[:, 2:], 0, 1)) + np.array([0.16, 0.34, 0.68]) * np.clip(d[:, 2:], 0, 1)
        out = sky.copy()
        k = np.flatnonzero(hit)
        nk = nr[k]
        nk = np.where((nk * d[k]).sum(axis=1, keepdims=True) > 0, -nk, nk)
        p = o[k] + d[k] * dist[k, None] + nk * (0.02 + 2e-4 * dist[k, None])
        sh, *_ = self.cast_through(p, np.broadcast_to(SUN, p.shape).copy(), 400.0, 1e-3, rounds=4)
        lit = np.clip(nk @ SUN, 0, 1) * ~sh
        amb = 0.42 + 0.18 * nk[:, 2]
        c = col[k, :3] ** 2.2 * (amb[:, None] * [0.92, 0.98, 1.1] + 1.35 * lit[:, None] * [1.08, 1.0, 0.88])
        c = (c / (1 + 0.25 * c)) ** (1 / 2.2)
        fog = np.exp(-dist[k] / 9000.0)[:, None] if not ortho else 1.0
        out[k] = c * fog + sky[k] * (1 - fog)
        out = out * glass[:, None] + veil
        return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8).reshape(h, w, 3))

    def ground(self, x, y, low=False):
        t, i, _ = self.T.cast([[x, y, 6000.0]], (0, 0, -1), 1e4, DRIVE)
        return 6000.0 - float(t[0]) if i[0] >= 0 else 0.0

    def spot(self, text, w, h):
        """-> [(label, picture)]"""
        if text.startswith("top:"):
            x, y, s = (float(v) for v in text[4:].split(","))
            return [(text, self.picture((x, y, self.ground(x, y) + 300), (0, 1e-9, -1), w=w, h=h, ortho=s))]
        if text.startswith("at:"):
            v = [float(q) for q in text[3:].split(",")]
            x, y, r = v[0], v[1], (v[2] if len(v) > 2 else 14.0)
            z = self.ground(x, y)
            out = []
            for a in (45, 135, 225, 315):
                e = np.array([x - np.sin(np.radians(a)) * r, y - np.cos(np.radians(a)) * r])
                ez = max(z, self.ground(*e)) + 0.35 * r
                out.append((f"{text} from {(a + 180) % 360}", self.picture((*e, ez), (x - e[0], y - e[1], z + 0.5 - ez), w=w, h=h)))
            return out
        v = [float(q) for q in text.split(",")] + [None] * 4
        pitch, up, fov = v[3] or 0.0, 1.3 if v[4] is None else v[4], v[5] or 70.0
        a, b = np.radians(v[2]), np.radians(pitch)
        z = up if up > 30 else self.ground(v[0], v[1]) + up
        return [(text, self.picture((v[0], v[1], z), (np.sin(a) * np.cos(b), np.cos(a) * np.cos(b), np.sin(b)), fov, w, h))]


def sheet(pics, out, cols=2):
    w, h = pics[0][1].size
    im = Image.new("RGB", (w * min(cols, len(pics)), h * ((len(pics) + cols - 1) // cols)))
    dr = ImageDraw.Draw(im)
    for k, (label, p) in enumerate(pics):
        x, y = k % cols * w, k // cols * h
        im.paste(p, (x, y))
        dr.text((x + 8, y + 6), label, fill=(255, 255, 0), stroke_width=1, stroke_fill=(0, 0, 0))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    im.save(out, quality=90)


def main():
    kw = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    track, out, *spots = [a for a in sys.argv[1:] if "=" not in a]
    t0 = time.time()
    R = Renderer(track)
    t1 = time.time()
    pics = [q for s in spots for q in R.spot(s, int(kw.get("w", 960)), int(kw.get("h", 540)))]
    sheet(pics, out)
    print(f"{out}: {len(pics)} pictures, load {t1 - t0:.1f} s, {(time.time() - t1) / len(pics):.1f} s each")


if __name__ == "__main__":
    main()
