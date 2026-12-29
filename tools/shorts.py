"""Cuts an upright film (1080 x 1920, 60 pictures a second) from the pictures of tools/drivefilm.py:

    py tools/shorts.py <edit.json> <out.mp4> [sound=<wav of tools/filmsound.py>] [still=1] [sheet=<out.jpg>]

edit.json: {"scenes": scenes.json, "ui": folder of the launcher pictures, "titles": [[from s, to s, "TEXT", y?, on a dark plate?], ...] (over the
film's own time, "|" starts a new line), "shots": [
  {"scene", "from", "seconds", "x": 0.5 or [from, to] (middle of the upright cut in the wide picture), "zoom": [1, 1.1],
   "lift", "place": "Zürich"},
  the same with "photo": {"file", "by", "at", "box"}: a line moves over from the photo to the game,
  or with "aerial": {"track", "plane": [a, b, c], "area": [x0, y0, x1, y1]}: the same against the aerial photo from above,
  {"ui": 1, "seconds": 6} the launcher, {"closing": ["Real roads for", "Assetto Corsa"], "scene", "from", "seconds"} the last picture]}
Numbers in "speed" of a shot: pictures of the scene per picture of the film. "way": [[time 0..1, line 0..1], ...].
sheet=: only a sheet of small pictures, two a second, to judge the cut."""

import hashlib
import json
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import cutfilm as cf  # noqa: E402

FPS, W, H = cf.FPS, 1080, 1920
PIECE = 24                # pictures of a shot whose motion blur is worked out together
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
    y = s.get("label", 1330)
    if px > 300:
        pill(d, min(px / 2, W / 2), y, "REAL", 60)
    if W - px > 300:
        pill(d, max((px + W) / 2, W / 2), y, "GAME", 60, fill=(225, 32, 38))
    d.text((40, 1420 if px > 300 else 1420), by, font=cf.ImageFont.truetype("C:/Windows/Fonts/seguisb.ttf", 26), fill=(255, 255, 255), stroke_width=2,
           stroke_fill=(0, 0, 0), anchor="lm")
    return a


@lru_cache(None)
def shot_of(ui, name):
    return Image.open(f"{ui}/{name}.png").convert("RGB").resize((W, H), Image.LANCZOS)


@lru_cache(1)
def points(ui):
    """Where the road, its two ends and the button are on the launcher's pictures (route.json)."""
    q = json.loads(Path(f"{ui}/route.json").read_text(encoding="utf-8"))
    k = W / q["width"]
    return {n: np.array(v, float) * k for n, v in q.items() if n != "width"}


def launcher(ui, t, n):
    """The app, upright: from the whole map to one road, a click on the start, one on the finish, build, the flight along it.
    The times are seconds of a shot of 6 s, others are stretched."""
    q, at = points(ui), t / n * 6.0
    d = lambda im: ImageDraw.Draw(im)  # noqa: E731
    if at < 1.2:                                                    # into the map, about the point that stands still
        z = ease(at / 1.15) * 21
        k, f = min(int(z), 20), min(z, 21) - min(int(z), 20)
        x, y = q["still"]
        grow = lambda im, s: im.transform((W, H), Image.AFFINE, (1 / s, 0, x - x / s, 0, 1 / s, y - y / s), Image.BICUBIC)  # noqa: E731
        a = shot_of(ui, f"z{k:03d}")
        im = grow(a, 2 ** (f * q["step"]))
        if f > 0.55:                                                # (the next picture, only where it already has a map)
            s = 2 ** ((f - 1) * q["step"])
            m = Image.new("L", (W, H), 0)
            ImageDraw.Draw(m).rectangle((x + (int(W * 0.09) - x) * s, y + (int(H * 0.03) - y) * s, x + (W - 4 - x) * s, y + (H - 4 - y) * s), fill=int(255 * (f - 0.55) / 0.45))
            im.paste(grow(shot_of(ui, f"z{k + 1:03d}"), s), (0, 0), m)
        for box in q["fixed"].astype(int):
            im.paste(a.crop(tuple(box)), tuple(box[:2]))
        return im
    if at >= 4.5:
        k = min(int((at - 4.5) / 1.5 * 44), 43)
        im = shot_of(ui, f"o{k:03d}").copy()
        return im
    A, B, G = q["road"][0], q["road"][-1], q["button"]
    im = shot_of(ui, "z021" if at < 1.9 else "t2").copy()
    if at >= 2.75:
        full, x, y = shot_of(ui, "t3"), *B.astype(int)
        done = ease((at - 2.8) / 0.75)
        im.paste(full.crop((x - 26, y - 26, x + 26, y + 26)), (x - 26, y - 26))
        m = Image.new("L", (W, H), 0)
        way = q["road"][: max(2, int(done * len(q["road"])))]
        d(m).line([tuple(v) for v in way], fill=255, width=22, joint="curve")
        im.paste(full, (0, 0), m)
        if done >= 1:
            im = full.copy()
    start = np.array([0.8 * W, 0.62 * H])
    legs = [(1.2, 1.8, start, A), (2.0, 2.65, A, B), (3.65, 4.15, B, G)]
    p = start
    for t0, t1, a, b in legs:
        if at >= t0:
            p = a + (b - a) * ease((at - t0) / (t1 - t0))
    press = False
    for click in (1.88, 2.73, 4.28):
        r = (at - click) / 0.4
        press = press or abs(at - click) < 0.07
        if 0 <= r < 1:
            lay = Image.new("RGBA", im.size, (0, 0, 0, 0))
            R = 24 + 100 * ease(r)
            ImageDraw.Draw(lay).ellipse((p[0] - R, p[1] - R, p[0] + R, p[1] + R), outline=(10, 132, 255, int(255 * (1 - r))), width=12)
            im.paste(lay, (0, 0), lay)
    keep, cf.U = cf.U, 1.4
    cf.cursor(d(im), p[0], p[1], press)
    cf.U = keep
    return im


def flag(d, x, y, s):
    """The Swiss flag, s = its side, x and y = its middle."""
    d.rounded_rectangle((x - s / 2, y - s / 2, x + s / 2, y + s / 2), s * 0.14, fill=(218, 41, 28))
    a, b = s * 0.31, s * 0.095
    d.rectangle((x - a, y - b, x + a, y + b), fill=(255, 255, 255))
    d.rectangle((x - b, y - a, x + b, y + a), fill=(255, 255, 255))


@lru_cache(None)
def icon(size):
    return Image.open(Path(__file__).resolve().parents[1] / "irlmap/web/static/icon-512.png").convert("RGBA").resize((size, size), Image.LANCZOS)


def badge(im, a=1.0, y=205):
    """Small, over every picture: which app this is, and where it works."""
    f, g = black(38), ImageFont.truetype("C:/Windows/Fonts/seguisb.ttf", 34)
    text = "Switzerland only, for now"
    w1, w2 = f.getlength("irlmap"), g.getlength(text)
    w = 22 + 48 + 14 + w1 + 26 + 38 + 14 + w2 + 30
    lay = Image.new("RGBA", (int(w) + 1, 76), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    d.rounded_rectangle((0, 0, w, 75), 38, fill=(16, 17, 20, 225))
    lay.paste(icon(48), (22, 14), icon(48))
    d.text((84, 37), "irlmap", font=f, fill=(255, 255, 255), anchor="lm")
    x = 84 + w1 + 26 + 19
    flag(d, x, 38, 38)
    d.text((x + 33, 37), text, font=g, fill=(228, 230, 235), anchor="lm")
    if a < 1:
        lay.putalpha(lay.getchannel("A").point(lambda v: int(v * a)))
    im.paste(lay, (int(W / 2 - w / 2), y - 38), lay)
    return im


def closing(e, s, t, n):
    """The last picture: what the app is, over the drive that goes on, dark and out of focus."""
    q = {**s, "from": s.get("from", 0) + t * (s.get("speed", 1) - 1)}
    im = upright(cf.shot_picture(s["scene"], q, t), s.get("x", 0.5), 1.05).resize((W // 8, H // 8), Image.BILINEAR)
    im = im.filter(ImageFilter.GaussianBlur(2.2)).resize((W, H), Image.BICUBIC)
    im = Image.blend(im, Image.new("RGB", (W, H), (10, 11, 14)), 0.25 + 0.42 * ease(t / 0.3))
    up = lambda at: ease((t - at) / 0.28)  # noqa: E731
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    a = up(0.0)
    size = int(260 * (0.85 + 0.15 * a))
    lay.paste(icon(size), (W // 2 - size // 2, 600 - size // 2), icon(size))
    d.text((W / 2, 830 + 20 * (1 - a)), "irlmap", font=black(150), fill=(255, 255, 255, int(255 * a)), anchor="mm")
    a = up(0.15)
    f = ImageFont.truetype("C:/Windows/Fonts/seguisb.ttf", 62)
    for k, line in enumerate(s["closing"]):
        d.text((W / 2, 985 + k * 80 + 20 * (1 - a)), line, font=f, fill=(240, 242, 246, int(255 * a)), anchor="mm")
    a = up(0.35)
    if a > 0:
        g, text = black(50), "Switzerland only, for now"
        y, w = 985 + len(s["closing"]) * 80 + 70 + 20 * (1 - a), g.getlength(text) + 180
        chip = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        c = ImageDraw.Draw(chip)
        c.rounded_rectangle((W / 2 - w / 2, y - 56, W / 2 + w / 2, y + 56), 56, fill=(255, 255, 255))
        flag(c, W / 2 - w / 2 + 72, y, 60)
        c.text((W / 2 - w / 2 + 124, y), text, font=g, fill=(18, 18, 20), anchor="lm")
        chip.putalpha(chip.getchannel("A").point(lambda v: int(v * a)))
        lay.alpha_composite(chip)
    im.paste(lay, (0, 0), lay)
    return im


def driven(e, s, t):
    """A picture of the game, upright, without words."""
    q = {**s, "from": s.get("from", 0) + t * (s.get("speed", 1) - 1)}
    f = t / s["seconds"]
    punch = 0.05 * (1 - ease(t / 0.18)) if e.get("punch") else 0         # (every cut lands with a small jump)
    im = upright(cf.shot_picture(s["scene"], q, t), between(s.get("x", 0.5), f), between(s.get("zoom", 1.0), f) + punch, between(s.get("y", 0.5), f))
    return cf.lift(im, s.get("lift", e.get("lift", 1.0)))


def smear(job):
    """Motion blur, for shots with "blur": the pictures between two pictures are worked out and averaged. What moves with the
    camera (the car) stays sharp, the road does not. A piece of a shot -> its folder with b00001.png for picture a, ..."""
    e, s, a, z = job
    src = cf.FRAMES / s["scene"]
    look = [e.get("punch"), e.get("lift"), {k: s.get(k) for k in ("scene", "from", "seconds", "speed", "x", "y", "zoom", "lift", "rain")}, a, z,
            sorted(q.stat().st_mtime for q in src.glob("f0000*.jpg"))]
    out = cf.FRAMES / "blur" / hashlib.blake2b(json.dumps(look).encode(), digest_size=10).hexdigest()
    if (out / "done").exists():
        return str(out)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    for k in range(a - 1, z + 2):
        driven(e, s, max(k, 0) / FPS).save(out / f"a{k - a + 1:05d}.png", compress_level=1)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-threads", "1", "-framerate", str(FPS), "-i", str(out / "a%05d.png"), "-vf",
                    f"format=yuv444p,minterpolate=fps={FPS * 8}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:me=epzs:vsbmc=0:search_param=48:scd=none,"
                    "tmix=frames=5,framestep=8,format=rgb24", "-fps_mode", "passthrough", "-start_number", "0", str(out / "b%05d.png")], check=True)
    for q in out.glob("a*.png"):
        q.unlink()
    if len(list(out.glob("b*.png"))) < z - a + 1:
        raise SystemExit(f"{out}: too few pictures")
    (out / "done").write_text("")
    return str(out)


def frame(job):
    e, s, t, at = job
    n = s["seconds"]
    if "closing" in s:
        return closing(e, s, t, n)
    elif "ui" in s:
        im = launcher(e["ui"], t, n)
    elif "photo" in s or "aerial" in s:
        im = compare(e, s, t, n)
    elif s.get("smeared"):
        k = round(t * FPS)
        im = Image.open(f"{s['smeared'][k // PIECE]}/b{k % PIECE + 1:05d}.png").convert("RGB")
    else:
        im = driven(e, s, t)
    if s.get("place"):
        a = min(ease(t / 0.15), ease((n - t) / 0.12))
        lay = Image.new("RGBA", im.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(lay)
        f = black(56)
        w = f.getlength(s["place"]) + 130
        x0, y = W / 2 - w / 2, s.get("label", 1330) - 150 if "photo" in s or "aerial" in s else 1500
        d.rounded_rectangle((x0, y - 52, x0 + w, y + 52), 52, fill=(18, 18, 20, int(235 * a)))
        d.ellipse((x0 + 34, y - 28, x0 + 74, y + 12), fill=(235, 40, 45, int(255 * a)))
        d.polygon([(x0 + 37, y + 2), (x0 + 71, y + 2), (x0 + 54, y + 32)], fill=(235, 40, 45, int(255 * a)))
        d.ellipse((x0 + 46, y - 16, x0 + 62, y), fill=(255, 255, 255, int(255 * a)))
        d.text((x0 + 92, y), s["place"], font=f, fill=(255, 255, 255, int(255 * a)), anchor="lm")
        im.paste(lay, (0, 0), lay)
    for q in e.get("titles", []):
        if q[0] <= at < q[1]:
            im = title(im, q[2], at - q[0] if q[0] else 1.0, q[1] - q[0] if q[0] else q[1] - at + 1.0, *q[3:5])
    return badge(im, y=1510 if "ui" in s else 205)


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
    with ProcessPoolExecutor(10) as pool:
        for s, todo in [(s, [pool.submit(smear, (e, s, a, min(a + PIECE, round(s["seconds"] * FPS)))) for a in range(0, round(s["seconds"] * FPS), PIECE)])
                        for s in e["shots"] if s.get("blur")]:
            s["smeared"] = [q.result() for q in todo]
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
