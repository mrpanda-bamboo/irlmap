"""Cuts an upright film (1080 x 1920, 60 pictures a second) from the pictures of tools/drivefilm.py:

    py tools/shorts.py <edit.json> <out.mp4> [sound=<wav of tools/filmsound.py>] [still=1] [sheet=<out.jpg>]

edit.json: {"scenes": scenes.json, "ui": folder of the launcher pictures, "titles": [[from s, to s, "TEXT", y?, on a dark plate?], ...] (over the
film's own time, "|" starts a new line), "shots": [
  {"scene", "from", "seconds", "x": 0.5 or [from, to] (middle of the upright cut in the wide picture), "zoom": [1, 1.1],
   "lift", "place": "Zürich"},
  the same with "photo": {"file", "by", "at", "box"}: a line moves over from the photo to the game,
  or with "aerial": {"track", "plane": [a, b, c], "area": [x0, y0, x1, y1]}: the same against the aerial photo from above,
  {"ui": 5, "seconds": 5} the launcher, {"ask": ["Which one", "is next?"], "seconds": 2} last picture]}
Numbers in "speed" of a shot: pictures of the scene per picture of the film. "way": [[time 0..1, line 0..1], ...].
sheet=: only a sheet of small pictures, two a second, to judge the cut."""

import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import cutfilm as cf  # noqa: E402

FPS, W, H = cf.FPS, 1080, 1920
cf.H, cf.W = H, H * 16 // 9
cf.U = cf.W / 3840
ease = cf.ease


@lru_cache(None)
def black(size):
    return ImageFont.truetype("C:/Windows/Fonts/seguibl.ttf", size)


def between(v, f):
    return v[0] + (v[1] - v[0]) * f if isinstance(v, list) else v


def upright(path, x, zoom=1.0, y=0.5):
    """An upright part of a wide picture: x, y = its middle, zoom 1 = the whole height."""
    im = cf.picture(path)
    w, h = im.size
    ch = h / zoom
    cw = ch * W / H
    x0, y0 = min(max(x * w - cw / 2, 0), w - cw), min(max(y * h - ch / 2, 0), h - ch)
    return im.resize((W, H), Image.LANCZOS, box=(x0, y0, x0 + cw, y0 + ch), reducing_gap=2.0)


def pill(d, x, y, text, size=46, anchor="m", fill=(18, 18, 20), ink=(255, 255, 255)):
    f = black(size)
    w = d.textlength(text, font=f) + size * 1.1
    x0 = x - w / 2 if anchor == "m" else x if anchor == "l" else x - w
    d.rounded_rectangle((x0, y - size * 0.85, x0 + w, y + size * 0.85), size * 0.85, fill=fill)
    d.text((x0 + w / 2, y), text, font=f, fill=ink, anchor="mm")


def title(im, text, t, n, y=330, plate=False):
    """Big words in the upper third, where the app's own buttons and texts do not reach."""
    a = min(1.0 if t < 0 else ease((t + 0.02) / 0.12), ease((n - t) / 0.12))
    if a <= 0:
        return im
    lines = text.split("|")
    size = min(104, *(int(104 * 930 / black(104).getlength(q)) for q in lines))
    size = int(size * (0.9 + 0.1 * ease(t / 0.16)))
    lay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    if plate:                        # (over a bright map)
        pill(d, W / 2, y, text, int(size * 0.8), fill=(18, 18, 20, int(245 * a)), ink=(255, 255, 255, int(255 * a)))
        lines = []
    for k, q in enumerate(lines):
        d.text((W / 2, y + k * size * 1.12), q, font=black(size), fill=(255, 255, 255, int(255 * a)), anchor="mm",
               stroke_width=max(size // 13, 1), stroke_fill=(0, 0, 0, int(235 * a)))
    im.paste(lay, (0, 0), lay)
    return im


@lru_cache(2)
def aerial(track, area):
    """The aerial photo (swisstopo) of an area of a track, 4 pixels a metre, and its corner."""
    from irlmap import ac
    from irlmap.geo import TILE, Frame
    from irlmap.sources import imagery
    q = json.loads((ac.ac_root() / "content/tracks" / track / "irlmap.json").read_text(encoding="utf-8"))["request"]
    frame = Frame.around(*(q["center"] or q["waypoints"][0]))
    i0, j0, i1, j1 = (int(np.floor(v / TILE)) for v in area)
    px = int(TILE * 4)
    im = Image.new("RGB", ((i1 - i0 + 1) * px, (j1 - j0 + 1) * px))
    for i in range(i0, i1 + 1):
        for j in range(j0, j1 + 1):
            im.paste(imagery.tile_image(frame, i, j, px, 27), ((i - i0) * px, (j1 - j) * px))
    return im, i0 * TILE, (j1 + 1) * TILE


def from_above(a, view, f):
    """The aerial photo as the game's camera sees the ground (a plane z = a x + b y + c) at part f of its flight."""
    im, x0, y1 = aerial(a["track"], tuple(a["area"]))
    mix = lambda p, q: np.array(p, float) + (np.array(q or p, float) - p) * f  # noqa: E731
    eye, to = mix(view["pos"], view.get("pos2")), mix(view["look"], view.get("look2"))
    z = (to - eye) / np.linalg.norm(to - eye)
    r = np.cross(z, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, z)
    k = 2 * np.tan(np.radians(between(view["fov"], f)) / 2) / H
    n = np.array([-a["plane"][0], -a["plane"][1], 1.0])
    # ray of picture point (px, py): z + r (px - W/2) k - u (py - H/2) k; it meets the plane at eye + ray * s / (n ray)
    M = np.stack([r * k, -u * k, z - r * W / 2 * k + u * H / 2 * k], 1)
    s = a["plane"][2] - n @ eye
    ground = s * M + np.outer(eye, n @ M)                  # (x, y, z) times w
    w = n @ M
    c = np.stack([(ground[0] - x0 * w) * 4, (y1 * w - ground[1]) * 4, w])
    c /= c[2, 2]
    return im.transform((W, H), Image.PERSPECTIVE, tuple(c.ravel()[:8]), Image.BICUBIC)


def compare(e, s, t, n):
    f = t / n
    game = cf.shot_picture(s["scene"], s, t)
    x = between(s.get("x", 0.5), ease(f))
    if "aerial" in s:
        k = (s.get("from", 0) + t) / s["length"]
        a, b, by = cf.lift(from_above(s["aerial"], s["view"], k), s["aerial"].get("lift", 1.0)), upright(game, 0.5), "© swisstopo"
    else:
        ph = s["photo"]
        z, at = 1.0 + 0.05 * f, ph.get("at", (0.3, 0.4))
        a, b = (cf.fit(q, z, at) for q in (cf.photo_part(ph["file"], tuple(ph.get("box", ()))), cf.picture(game)))
        x0 = int(min(max(x * cf.W - W / 2, 0), cf.W - W))
        a, b = (q.crop((x0, 0, x0 + W, H)) for q in (a, b))
        by = "Photo: " + ph["by"]
    b = cf.lift(b, s.get("lift", 0.8))
    way = s.get("way", [[0, 1.0], [0.16, 1.0], [0.42, 0.0], [0.60, 0.0], [0.80, 0.5], [1, 0.5]])
    line = 1.0
    for (t0, l0), (t1, l1) in zip(way, way[1:]):
        if f >= t0:
            line = l0 + (l1 - l0) * ease((f - t0) / (t1 - t0))
    px = int(line * W)
    if px < W:
        a.paste(b.crop((px, 0, W, H)), (px, 0))
    d = ImageDraw.Draw(a)
    if 0 < px < W:
        d.rectangle((px - 4, 0, px + 4, H), fill=(255, 255, 255))
        d.ellipse((px - 44, H / 2 - 44, px + 44, H / 2 + 44), fill=(255, 255, 255))
        for q in (-1, 1):
            d.polygon([(px + q * 30, H / 2), (px + q * 12, H / 2 - 16), (px + q * 12, H / 2 + 16)], fill=(30, 30, 32))
    y = 1330
    if px > 300:
        pill(d, min(px / 2, W / 2), y, "REAL", 60)
    if W - px > 300:
        pill(d, max((px + W) / 2, W / 2), y, "GAME", 60, fill=(225, 32, 38))
    d.text((40, 1420 if px > 300 else 1420), by, font=cf.ImageFont.truetype("C:/Windows/Fonts/seguisb.ttf", 26), fill=(255, 255, 255), stroke_width=2,
           stroke_fill=(0, 0, 0), anchor="lm")
    return a


def launcher(ui, t, n):
    """The app, upright: the map of Switzerland, into Zürich, one click, build, the place in 3D."""
    f = t / n
    if f < 0.24:
        g = ease(f / 0.24)
        im = upright(f"{ui}/u0.png", 0.60 + 0.03 * g, 1.0 + 1.6 * g * g, 0.5 - 0.17 * g)
        if f > 0.18:
            im = Image.blend(im, upright(f"{ui}/u1.png", 0.5785, 1.0), ease((f - 0.18) / 0.06))
        return im
    if f < 0.72:
        done = f >= 0.42
        g = ease((f - 0.47) / 0.10)
        x, z, y = 0.5785 + (0.273 - 0.5785) * g, 1.0 + 0.32 * g, 0.5 - 0.12 * g
        im = upright(f"{ui}/{'u2' if done else 'u1'}.png", x, z, y)
        cw = W / H / z * 9 / 16
        left = min(max(x - cw / 2, 0), 1 - cw)
        top = min(max(y - 0.5 / z, 0), 1 - 1 / z)
        a, b = np.array([0.5785, 0.5205]), np.array([0.270, 0.4205])
        p = a + (np.array([0.70, 0.85]) - a) * (1 - ease((f - 0.24) / 0.15)) if not done else a + (b - a) * ease((f - 0.46) / 0.15)
        px, py = (p[0] - left) / cw * W, (p[1] - top) * z * H
        d = ImageDraw.Draw(im)
        for at in (0.42, 0.655):
            q = (f - at) / 0.07
            if 0 <= q < 1:
                r = 30 + 90 * ease(q)
                lay = Image.new("RGBA", im.size, (0, 0, 0, 0))
                ImageDraw.Draw(lay).ellipse((px - r, py - r, px + r, py + r), outline=(10, 132, 255, int(255 * (1 - q))), width=12)
                im.paste(lay, (0, 0), lay)
                d = ImageDraw.Draw(im)
        keep, cf.U = cf.U, 1.3
        cf.cursor(d, px, py, min(abs(f - 0.42), abs(f - 0.655)) < 0.015)
        cf.U = keep
        return im
    k = min(int((f - 0.72) / 0.28 * 48), 47)
    return upright(f"{ui}/o{k:03d}.png", 0.5, 1.12, 0.48)


def ask(lines, t, n):
    im = Image.new("RGB", (W, H), (13, 14, 17))
    s = int(330 * (0.92 + 0.08 * ease(t / 0.4)))
    pic = Image.open(Path(__file__).resolve().parents[1] / "irlmap/web/static/icon-512.png").convert("RGBA").resize((s, s), Image.LANCZOS)
    im.paste(pic, (W // 2 - s // 2, 560 - s // 2), pic)
    d = ImageDraw.Draw(im)
    size = min(120, *(int(120 * 920 / black(120).getlength(q)) for q in lines))
    for k, q in enumerate(lines):
        d.text((W / 2, 860 + k * size * 1.15), q, font=black(size), fill=(255, 255, 255), anchor="mm")
    y = 860 + len(lines) * size * 1.15 + 60
    pill(d, W / 2, y, "Write it in the comments", 46, fill=(225, 32, 38))
    d.text((W / 2, y + 130), "irlmap for Assetto Corsa", font=ImageFont.truetype("C:/Windows/Fonts/seguisb.ttf", 44), fill=(170, 174, 182), anchor="mm")
    flash = max(0.0, 1 - t / 0.12)
    return Image.blend(im, Image.new("RGB", (W, H), (255, 255, 255)), flash * 0.7) if flash else im


def frame(job):
    e, s, t, at = job
    n = s["seconds"]
    if "ask" in s:
        im = ask(s["ask"], t, n)
    elif "ui" in s:
        im = launcher(e["ui"], t, n)
    elif "photo" in s or "aerial" in s:
        im = compare(e, s, t, n)
    else:
        q = {**s, "from": s.get("from", 0) + t * (s.get("speed", 1) - 1)}
        f = t / n
        punch = 0.05 * (1 - ease(t / 0.18)) if e.get("punch") else 0         # (every cut lands with a small jump)
        im = upright(cf.shot_picture(s["scene"], q, t), between(s.get("x", 0.5), f), between(s.get("zoom", 1.0), f) + punch, between(s.get("y", 0.5), f))
        g = s.get("lift", e.get("lift", 1.0))
        im = cf.lift(im, g)
    if s.get("place"):
        a = min(ease(t / 0.15), ease((n - t) / 0.12))
        lay = Image.new("RGBA", im.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(lay)
        f = black(56)
        w = f.getlength(s["place"]) + 130
        x0, y = W / 2 - w / 2, 1180 if "photo" in s or "aerial" in s else 1330
        d.rounded_rectangle((x0, y - 52, x0 + w, y + 52), 52, fill=(18, 18, 20, int(235 * a)))
        d.ellipse((x0 + 34, y - 28, x0 + 74, y + 12), fill=(235, 40, 45, int(255 * a)))
        d.polygon([(x0 + 37, y + 2), (x0 + 71, y + 2), (x0 + 54, y + 32)], fill=(235, 40, 45, int(255 * a)))
        d.ellipse((x0 + 46, y - 16, x0 + 62, y), fill=(255, 255, 255, int(255 * a)))
        d.text((x0 + 92, y), s["place"], font=f, fill=(255, 255, 255, int(255 * a)), anchor="lm")
        im.paste(lay, (0, 0), lay)
    for q in e.get("titles", []):
        if q[0] <= at < q[1]:
            im = title(im, q[2], at - q[0] if q[0] else 1.0, q[1] - q[0] if q[0] else q[1] - at + 1.0, *q[3:5])
    return im


def raw(job):
    return frame(job).tobytes()


def small(job):
    im = frame(job).resize((216, 384), Image.LANCZOS)
    ImageDraw.Draw(im).text((5, 367), f"{job[3]:.1f}", fill="yellow")
    return im


def main(edit, out):
    e = json.loads(Path(edit).read_text(encoding="utf-8"))
    film = json.loads(Path(e["scenes"]).read_text(encoding="utf-8"))["scenes"]
    jobs, at = [], 0.0
    for s in e["shots"]:
        if "aerial" in s:
            s["view"], s["length"] = film[s["scene"]], film[s["scene"]]["seconds"]
        jobs += [(e, s, k / FPS, at + k / FPS) for k in range(round(s["seconds"] * FPS))]
        at += round(s["seconds"] * FPS) / FPS
    say = {a.split("=", 1)[0]: a.split("=", 1)[1] for a in sys.argv if "=" in a}
    if "sheet" in say:
        with ProcessPoolExecutor(8) as pool:
            pics = list(pool.map(small, jobs[5::20]))
        c = 10
        sh = Image.new("RGB", (216 * c, 384 * -(-len(pics) // c)))
        for k, p in enumerate(pics):
            sh.paste(p, (k % c * 216, k // c * 384))
        sh.save(say["sheet"], quality=88)
        print(f"{say['sheet']}: {at:.1f} s")
        return
    sound = ["-i", say["sound"], "-c:a", "aac", "-b:a", "256k"] if "sound" in say else []
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                           *sound, "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-maxrate", "24M", "-bufsize", "48M", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709",
                           "-color_trc", "bt709", "-vf", "scale=out_color_matrix=bt709", "-shortest", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    with ProcessPoolExecutor(8) as pool:
        for k in range(0, len(jobs), 64):
            for b in pool.map(raw, jobs[k:k + 64]):
                ff.stdin.write(b)
    ff.stdin.close()
    if ff.wait():
        raise SystemExit("ffmpeg failed")
    print(f"{out}: {at:.1f} s, {Path(out).stat().st_size / 2**20:.0f} MB")


if __name__ == "__main__":
    main(*[a for a in sys.argv[1:] if "=" not in a])
