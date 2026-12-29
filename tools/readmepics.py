"""The pictures of the README, from the pictures of tools/drivefilm.py and the comparison photos of the film:

    py tools/readmepics.py <edit.json> <folder>

Single pictures, the two comparisons (photo left, game right, the photographer named) and one drive in four weathers."""

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.argv.append("w=1920")
import cutfilm as C  # noqa: E402

SINGLE = {"zurich": ("zh3_wheel", 1.5), "pass": ("kl3_chase", 2.2), "bridge": ("zh3_top", 3.3), "drone": ("kl3_high", 0.4),
          "bern": ("be3_low", 1.6), "traffic": ("zh_chase", 1.0)}
WEATHER = (("Sun", 0.8), ("Rain", 4.4), ("Fog", 7.0), ("Snow", 10.2))


def shot(scene, s, g):
    return C.lift(C.fit(C.picture(str(C.FRAMES / scene / f"f{round(s * C.FPS):05d}.jpg"))), g)


def tag(im, text, x, y, size=30, right=False):
    d = ImageDraw.Draw(im, "RGBA")
    f = ImageFont.truetype("C:/Windows/Fonts/seguisb.ttf", size)
    w = d.textlength(text, font=f)
    x = x - w - 36 if right else x
    d.rounded_rectangle((x, y, x + w + 36, y + size + 22), (size + 22) // 2, fill=(18, 18, 20, 215))
    d.text((x + 18, y + (size + 22) / 2), text, font=f, fill="white", anchor="lm")


def save(im, path, w=1600):
    im = im.resize((w, round(im.height * w / im.width)), Image.LANCZOS)
    im.save(path, quality=86, optimize=True, progressive=True)
    print(path, path.stat().st_size // 1024, "KB")


def compare(ph, game, path):
    """Both pictures whole, side by side."""
    im = C.picture(ph["file"])
    if "box" in ph:
        w, h = im.size
        x0, y0, x1, y1 = ph["box"]
        im = im.crop((int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)))
    out = Image.new("RGB", (2 * C.W + 12, C.H), "white")
    out.paste(C.fit(im, 1.0, tuple(ph.get("at", (0.5, 0.5)))), (0, 0))
    out.paste(game, (C.W + 12, 0))
    tag(out, "Real life", 40, 40, 56)
    tag(out, "In the game", C.W + 52, 40, 56)
    tag(out, "Photo: " + ph["by"], 40, C.H - 90, 30)
    save(out, path, 2000)


def main():
    e = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    to, g = Path(sys.argv[2]), e.get("lift", 1.0)
    for name, (scene, s) in SINGLE.items():
        save(shot(scene, s, g), to / f"{name}.jpg")
    out = Image.new("RGB", (2 * C.W + 12, 2 * C.H + 12), "white")
    for k, (name, s) in enumerate(WEATHER):
        im = shot("zh_wx_all", s, 0.72 if name == "Snow" else g)
        tag(im, name, 40, 40, 56)
        out.paste(im, ((k % 2) * (C.W + 12), (k // 2) * (C.H + 12)))
    save(out, to / "weather.jpg", 2000)
    for s in e["shots"]:
        if "split" in s:
            last = len(list((C.FRAMES / s["split"]).glob("f*.jpg"))) - 1
            k = round(6.6 * C.FPS) if "from" in s else last
            compare(s.get("photo") or e["photo"], shot(s["split"], k / C.FPS, g), to / f"compare_{'klausen' if 'from' in s else 'basel'}.jpg")


if __name__ == "__main__":
    main()
