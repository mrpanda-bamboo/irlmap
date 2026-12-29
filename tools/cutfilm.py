"""Cuts the film from the pictures of tools/drivefilm.py:

    py tools/cutfilm.py <edit.json> <out.mp4> [w=3840] [sound=<wav of tools/filmsound.py>] [still=1]

edit.json: {"ui": folder of the launcher pictures, "photo": {"file", "by"}, "shots": [
  {"scene": name, "from": s, "seconds": s, "text": "...", "zoom": [1.0, 1.05]}, {"launcher": 3.2, "text": "..."},
  {"split": scene, "seconds": 9, "text": "..."}, {"still": [files], "seconds": 4, "text"}, {"end": 3}]}
  {"words": ["REAL ROADS.", ...], "seconds": 2} (on black), {"logo": 1.5}; "labels": [[s, "Sun"], ...] change on the way;
  a split may have its own "photo": {"file", "by", "at": [x, y], "box": [x0, y0, x1, y1] (part of the photo)} and shows the
  moving scene with "from".
still=1: a rough cut; where only the four trial pictures of a scene exist, they stand for it.
Pictures are made on several cores and piped to ffmpeg in order (60 per second)."""

import json
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS = 60
FRAMES = Path(tempfile.gettempdir()) / "irlmap_film"
W = next((int(a[2:]) for a in sys.argv if a.startswith("w=")), 3840)
H = W * 9 // 16
ROUGH = "still=1" in sys.argv
U = W / 3840


def ease(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


@lru_cache(None)
def font(size, bold=True):
    return ImageFont.truetype("C:/Windows/Fonts/" + ("seguisb.ttf" if bold else "segoeui.ttf"), int(size * U))


@lru_cache(4)
def picture(path):
    return Image.open(path).convert("RGB")


def fit(im, zoom=1.0, at=(0.5, 0.5)):
    """The picture cut to 16:9 and zoomed about a point, at the size of the film."""
    w, h = im.size
    cw, ch = (w, w * 9 / 16) if w * 9 <= h * 16 else (h * 16 / 9, h)
    x0, y0 = (w - cw) / 2 + cw * (1 - 1 / zoom) * at[0], (h - ch) / 2 + ch * (1 - 1 / zoom) * at[1]
    return im.resize((W, H), Image.LANCZOS, box=(x0, y0, x0 + cw / zoom, y0 + ch / zoom), reducing_gap=2.0)


def lift(im, g):
    """Brighter shadows: gamma g on the dark half, the lights stay as they are."""
    x = np.linspace(0, 1, 256)
    t = (x ** g * (1 - x) + x * x) * 255
    return im.point(list(np.rint(t).astype(int)) * 3)


def caption(im, text, a, small="", x=170, y=1880, size=92):
    """Text at the bottom left on a soft shadow; a: 0..1 how far it is in."""
    if a <= 0 or not text:
        return im
    lay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    shade = np.zeros((H, 1), np.uint8)
    r = np.linspace(0, 1, H)
    shade[:, 0] = np.clip((r - 0.72) / 0.28, 0, 1) ** 1.3 * 120 * a
    lay.paste(Image.new("RGBA", im.size, (0, 0, 0, 255)), (0, 0), Image.fromarray(shade).resize(im.size))
    dx = (1 - ease(a)) * -60
    d = ImageDraw.Draw(lay)
    if small == "pill":              # (over a bright map: white text on a dark plate)
        small = ""
        d.rounded_rectangle(((x + dx - 56) * U, (y - 112) * U, (x + dx + 56) * U + d.textlength(text, font=font(size)), (y + 50) * U),
                            70 * U, fill=(18, 18, 20, int(235 * a)))
    d.text(((x + dx) * U, y * U), text, font=font(size), fill=(255, 255, 255, int(255 * a)), anchor="ls")
    if small:
        d.text(((x + dx) * U, (y + 80) * U), small, font=font(46, False), fill=(255, 255, 255, int(205 * a)), anchor="ls")
    im.paste(lay, (0, 0), lay)
    return im


def fade(t, n, first=0.35, last=0.3):
    return min(ease(t / first), ease((n - t) / last))


def cursor(d, x, y, press):
    s = 62 * U * (0.86 if press else 1)
    p = [(0, 0), (0, 1.0), (0.24, 0.78), (0.40, 1.14), (0.55, 1.07), (0.40, 0.72), (0.72, 0.70)]
    d.polygon([(x + a * s, y + b * s) for a, b in p], fill=(20, 20, 22), outline=(255, 255, 255), width=max(int(4 * U), 1))


def launcher(ui, t, n):
    """Map of Switzerland, zoom to the place, one click sets the area, the 3D view turns."""
    a, b, c = n * 0.20, n * 0.46, n * 0.66
    if t < a:
        im = fit(picture(f"{ui}/u0.png"), 1 + 0.5 * ease(t / a) ** 2, (0.60, 0.32))
        f = (t - a * 0.72) / (a * 0.28)
        if f > 0:
            im = Image.blend(im, fit(picture(f"{ui}/u1.png")), ease(f))
    elif t < c:
        im = fit(picture(f"{ui}/{'u1' if t < b else 'u2'}.png"))
        d = ImageDraw.Draw(im)
        click, build = (0.5785, 0.5205), (0.270, 0.4205)
        if t < b:
            e = ease((t - a) / (b - a) * 1.25)
            p = (0.80 + (click[0] - 0.80) * e, 0.86 + (click[1] - 0.86) * e)
        else:
            e = ease((t - b) / (c - b) * 1.3)
            p = (click[0] + (build[0] - click[0]) * e, click[1] + (build[1] - click[1]) * e)
        near = abs(t - b) < 0.07 or c - t < 0.08
        cursor(d, p[0] * W, p[1] * H, near)
    else:
        k = min(int((t - c) / (n - c) * 48), 47)
        im = fit(picture(f"{ui}/o{k:03d}.png"), 1.04)
    return im


@lru_cache(2)
def photo_part(file, box):
    im = Image.open(file).convert("RGB")
    return im.crop([round(v * im.size[k % 2]) for k, v in enumerate(box)]) if box else im


def split(ph, game, t, n):
    """The photo on the left, the game on the right, from the same place; the line sweeps."""
    z = 1.0 + ph.get("zoom", 0.06) * ease(t / n)
    at, by = ph.get("at", (0.30, 0.40)), ph["by"]
    a, b = fit(photo_part(ph["file"], tuple(ph.get("box", ()))), z, at), fit(picture(game), z, at)
    if ph.get("lift"):
        b = lift(b, ph["lift"])
    f = t / n
    way = ((0.05, 1.0), (0.26, 0.5), (0.36, 0.5), (0.52, 0.04), (0.68, 0.04), (0.88, 0.5), (1.01, 0.5))   # (time, line)
    x = 1.0
    for (t0, x0), (t1, x1) in zip(way, way[1:]):
        if f >= t0:
            x = x0 + (x1 - x0) * ease((f - t0) / (t1 - t0))
    px = int(x * W)
    if px < W:
        a.paste(b.crop((px, 0, W, H)), (px, 0))
    d = ImageDraw.Draw(a)
    w = max(int(5 * U), 1)
    d.rectangle((px - w, 0, px + w, H), fill=(255, 255, 255))
    r = 46 * U
    d.ellipse((px - r, H / 2 - r, px + r, H / 2 + r), fill=(255, 255, 255))
    for s in (-1, 1):
        d.polygon([(px + s * 30 * U, H / 2), (px + s * 12 * U, H / 2 - 16 * U), (px + s * 12 * U, H / 2 + 16 * U)], fill=(30, 30, 32))
    for text, cx, on in (("Real life", px - 60 * U, px > 620 * U), ("In game", px + 60 * U, W - px > 620 * U)):
        if on:
            right = text == "Real life"
            tw = d.textlength(text, font=font(64))
            bx = cx - tw - 56 * U if right else cx
            d.rounded_rectangle((bx, 130 * U, bx + tw + 56 * U, 236 * U), 53 * U, fill=(18, 18, 20))
            d.text((bx + 28 * U, 183 * U), text, font=font(64), fill=(255, 255, 255), anchor="lm")
    d.text((W - 60 * U, H - 46 * U), "Photo: " + by, font=font(34, False), fill=(255, 255, 255), anchor="rs",
           stroke_width=max(int(2 * U), 1), stroke_fill=(0, 0, 0))
    return a


def fuel(im, t, n):
    """The refuelling panel of the game (irlmap_hud): 15 s until the tank is full, shown faster."""
    if t < 0:
        return im
    f = ease((t - 0.35) / (n - 1.0)) if t > 0.35 else 0.0
    a = ease(t / 0.3)
    lay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    w, h, x, y = 1240, 330, 1300, 250 - (1 - a) * 60
    d.rounded_rectangle((x * U, y * U, (x + w) * U, (y + h) * U), 44 * U, fill=(16, 18, 21, int(225 * a)))
    full = f >= 0.999
    d.text(((x + 64) * U, (y + 120) * U), "Tank is full" if full else "Refuelling", font=font(88), fill=(255, 255, 255, int(255 * a)), anchor="ls")
    left = "" if full else f"{int(np.ceil(15 * (1 - f)))} s"
    d.text(((x + w - 64) * U, (y + 120) * U), left, font=font(88), fill=(60, 214, 120, int(255 * a)), anchor="rs")
    x0, x1, by = x + 64, x + w - 64, y + 172
    d.rounded_rectangle((x0 * U, by * U, x1 * U, (by + 26) * U), 13 * U, fill=(70, 74, 80, int(255 * a)))
    level = 0.12 + 0.88 * f
    d.rounded_rectangle((x0 * U, by * U, (x0 + (x1 - x0) * level) * U, (by + 26) * U), 13 * U, fill=(60, 214, 120, int(255 * a)))
    d.text((x0 * U, (y + 272) * U), f"{level * 64:.0f} / 64 l", font=font(52, False), fill=(200, 204, 210, int(255 * a)), anchor="ls")
    im.paste(lay, (0, 0), lay)
    return im


def words(lines, t, n):
    """Big words on black, one after the other; they come in fast and drift a little."""
    im = Image.new("RGB", (W, H))
    k = min(int(t / n * len(lines)), len(lines) - 1)
    m = n / len(lines)
    u = t - k * m
    a = min(ease(u / 0.10), ease((m - u) / 0.16))
    size = 250 * (1.10 - 0.07 * ease(u / 0.35) - 0.03 * (1 - u / m))
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype("C:/Windows/Fonts/seguibl.ttf", max(int(size * U), 1))
    d.text((W / 2, H / 2), lines[k], font=f, fill=(int(255 * a),) * 3, anchor="mm")
    return im


def logo(t, n):
    im = Image.new("RGB", (W, H))
    a = min(ease(t / 0.05), ease((n - t) / 0.12))
    s = int(560 * U * (1.12 - 0.12 * ease(t / 0.5) + 0.03 * t / n))
    pic = Image.open(Path(__file__).resolve().parents[1] / "irlmap/web/static/icon-512.png").convert("RGBA").resize((s, s), Image.LANCZOS)
    im.paste(pic, (W // 2 - s // 2, int(900 * U) - s // 2), pic)
    ImageDraw.Draw(im).text((W / 2, 1500 * U), "irlmap", font=font(230), fill=(255, 255, 255), anchor="ms")
    im = Image.blend(Image.new("RGB", (W, H)), im, a)
    flash = max(0.0, 1 - t / 0.14)
    return Image.blend(im, Image.new("RGB", (W, H), (255, 255, 255)), flash * 0.85) if flash else im


def label(im, items, t, n):
    """The name of what one sees now, changing on the way (top left)."""
    for k, (at, text) in enumerate(items):
        until = items[k + 1][0] if k + 1 < len(items) else n
        if at <= t < until:
            a = min(ease((t - at) / 0.18), ease((until - t) / 0.18))
            lay = Image.new("RGBA", im.size, (0, 0, 0, 0))
            d = ImageDraw.Draw(lay)
            f = ImageFont.truetype("C:/Windows/Fonts/seguibl.ttf", int(190 * U))
            d.text((170 * U, 300 * U), text, font=f, fill=(255, 255, 255, int(255 * a)), anchor="lm",
                   stroke_width=max(int(3 * U), 1), stroke_fill=(0, 0, 0, int(90 * a)))
            im.paste(lay, (0, 0), lay)
    return im


def shot_picture(scene, s, t):
    """The file of a scene at t seconds of the shot. In a rough cut the four trial pictures share the shot."""
    folder = FRAMES / scene
    if ROUGH and not (folder / "f00010.jpg").exists():
        have = sorted(folder.glob("f*.jpg"))
        return str(have[min(int(t / s["seconds"] * len(have)), len(have) - 1)])
    k = int(round((s.get("from", 0) + t) * FPS))
    if "hold" in s:                     # the picture stands still from there on
        k = min(k, int(s["hold"] * FPS))
    return str(folder / f"f{k:05d}.jpg")


def end(t, n):
    im = Image.new("RGB", (W, H), (13, 14, 17))
    logo = Image.open(Path(__file__).resolve().parents[1] / "irlmap/web/static/icon-512.png").convert("RGBA")
    s = int(430 * U * (0.94 + 0.06 * ease(t / 0.6)))
    logo = logo.resize((s, s), Image.LANCZOS)
    im.paste(logo, (W // 2 - s // 2, int(760 * U) - s // 2), logo)
    d = ImageDraw.Draw(im)
    d.text((W / 2, 1210 * U), "irlmap", font=font(190), fill=(255, 255, 255), anchor="ms")
    d.text((W / 2, 1340 * U), "Real Swiss roads for Assetto Corsa. Free on GitHub.", font=font(74, False), fill=(190, 194, 202), anchor="ms")
    a = min(ease(t / 0.35), ease((n - t) / 0.4))
    return Image.blend(Image.new("RGB", (W, H)), im, a)


def frame(job):
    e, s, t = job
    n = s.get("launcher") or s.get("end") or s.get("logo") or s["seconds"]
    if "words" in s:
        return words(s["words"], t, n).tobytes()
    if "logo" in s:
        return logo(t, n).tobytes()
    if "launcher" in s:
        im = launcher(e["ui"], t, n)
    elif "end" in s:
        return end(t, n).tobytes()
    elif "split" in s:
        game = shot_picture(s["split"], s, t) if "from" in s else str(sorted((FRAMES / s["split"]).glob("f*.jpg"))[-1])
        im = split(s.get("photo") or e["photo"], game, t, n)
    elif "still" in s:
        k = min(int(t / n * len(s["still"])), len(s["still"]) - 1)
        im = fit(picture(s["still"][k]), 1 + 0.04 * (t / n), s.get("at", (0.5, 0.5)))
    else:
        z = s.get("zoom", [1, 1])
        im = fit(picture(shot_picture(s["scene"], s, t)), z[0] + (z[1] - z[0]) * t / n)
        g = s.get("lift", e.get("lift", 1.0))
        im = lift(im, float(np.interp(t, *zip(*g))) if isinstance(g, list) else g)
        if "fuel" in s:                     # from this second on the panel fills up
            im = fuel(im, t - s["fuel"], n - s["fuel"])
    if "labels" in s:
        im = label(im, s["labels"], t, n)
    im = caption(im, s.get("text", ""), fade(t, n), "pill" if "launcher" in s else s.get("small", ""))
    return im.tobytes()


def main(edit, out):
    e = json.loads(Path(edit).read_text(encoding="utf-8"))
    jobs = []
    for s in e["shots"]:
        n = s.get("launcher") or s.get("end") or s.get("logo") or s["seconds"]
        jobs += [(e, s, k / FPS) for k in range(round(n * FPS))]
    sound = next((a[6:] for a in sys.argv if a.startswith("sound=")), None)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                           "-i", "-", *(["-i", sound, "-c:a", "aac", "-b:a", "256k"] if sound else []), "-c:v", "libx264", "-preset", "slow", "-crf", str(26 if ROUGH else e.get("crf", 17)), "-pix_fmt", "yuv420p",
                           "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    with ProcessPoolExecutor(8) as pool:       # (a window of pictures at a time: they are 25 MB each)
        for k in range(0, len(jobs), 64):
            for b in pool.map(frame, jobs[k:k + 64]):
                ff.stdin.write(b)
    ff.stdin.close()
    ff.wait()
    print(f"{out}: {len(jobs) / FPS:.1f} s, {Path(out).stat().st_size / 2**20:.0f} MB")


if __name__ == "__main__":
    main(*[a for a in sys.argv[1:] if "=" not in a])
