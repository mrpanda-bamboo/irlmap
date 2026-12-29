"""Shows what the cameras of tools/drivefilm.py will see, without the game (a second per picture):

    py tools/filmplan.py <scenes.json> <scene> <out.jpg> [view ...]

The car is driven along its lane by the numbers of the scene and drawn as a frame of lines; three pictures per camera."""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render  # noqa: E402
from irlmap import ac  # noqa: E402


def drive(c, lane):
    """Places (x, y, z local) of the car every 1/60 s from the start of the film on, as drivefilm's probe drives."""
    p = np.array(lane["p"], float).reshape(-1, 3)
    p = np.stack([p[:, 0], -p[:, 2], p[:, 1]], 1)
    v = np.array(lane["v"], float)
    n = len(p)
    i = int(np.hypot(*(p[:, :2] - c["at"]).T).argmin())
    if lane.get("loop"):
        p, v = np.roll(p, -i, 0), np.roll(v, -i)
        i = 0
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    at, now, out = s[i], c.get("kmh", 60) * 0.8, []
    end = c.get("skip", 3) + c["seconds"] + 1
    for _ in range(int(end * 60)):
        k = min(int(np.searchsorted(s, at)), n - 14)
        vt = min(c.get("kmh", 60), *(v[k + q] * c.get("push", 1.25) + q * 2 for q in range(1, 13)))
        now += np.clip(vt - now, -28 / 60, 14 / 60)
        at += now / 3.6 / 60
        out.append([np.interp(at, s, p[:, q]) for q in range(3)] + [now])
    return np.array(out)[int(c.get("skip", 3) * 60):], p, s, s[i]


def along(x, f, d):
    return d if x is None else x[0] + (x[1] - x[0]) * f if isinstance(x, list) else x


def pose(v, way, i, f, p, s, s0):
    car = way[i, :3]
    j = np.arange(max(i - 20, 0), min(i + 21, len(way) - 1))
    h = (way[j + 1, :3] - way[j, :3]).mean(0)
    h[2] = 0
    h /= np.linalg.norm(h)
    r, up = np.array([h[1], -h[0], 0]), np.array([0, 0, 1.0])
    cam = v.get("cam", "chase")
    if cam == "orbit":
        a = np.radians(along(v.get("angle"), f, 0))
        eye = car + (r * np.sin(a) - h * np.cos(a)) * along(v.get("dist"), f, 8) + up * along(v.get("high"), f, 2)
        to = car + up * along(v.get("over"), f, 0.6) + h * along(v.get("lead"), f, 0)
    elif cam == "mount":
        eye, to = (car - r * q[0] + up * q[1] + h * q[2] for q in (v["eye"], v["aim"]))
    elif cam == "fly":
        mix = lambda a, b: np.array(a) + (np.array(b or a) - a) * f  # noqa: E731
        eye = mix(v["pos"], v.get("pos2"))
        to = mix(v["look"], v.get("look2")) if v.get("look") else car + up * 0.6
    elif cam == "fixed":
        eye, to = np.array(v["pos"], float), np.array(v["look"], float)
    elif cam == "low":
        at = lambda m: np.array([np.interp(s0 + m, s, p[:, q]) for q in range(3)])  # noqa: E731
        m, right, high = v["beside"]
        d = at(m + 4) - at(m - 4)
        d /= np.linalg.norm(d)
        eye = at(m) + np.array([d[1], -d[0], 0]) * right + up * high
        to = at(m + v["aim"]) + up * 0.8 if v.get("aim") else car + up * 0.5
    elif cam in ("hood", "cockpit"):
        eye, to = car + h * 0.75 + up * 1.12, car + h * 9 + up * 1.12
    else:
        eye, to = car - h * v.get("back", 6.2) + up * v.get("high", 1.75), car + h * 6 + up * 0.8
    return eye, to - eye, car, h, r


def main(file, name, out, *only):
    film = json.loads(Path(file).read_text(encoding="utf-8"))
    c = {**film, **film["scenes"][name]}
    lanes = json.loads((ac.ac_root() / "content/tracks" / c["track"] / "data/irlmap_lanes.json").read_text())["lanes"]
    way, p, s, s0 = drive(c, lanes[c.get("lane", 0)])
    print(f"{name}: {way[:, 3].min():.0f}-{way[:, 3].max():.0f} km/h, from ({way[0, 0]:.0f}, {way[0, 1]:.0f}) to ({way[-1, 0]:.0f}, {way[-1, 1]:.0f})")
    R = render.Renderer(c["track"])
    w, h = 800, 450
    pics = []
    for v in c.get("views") or [{}]:
        if only and v.get("name") not in only:
            continue
        v = {**{k: q for k, q in c.items() if k != "views"}, "at": 0, "seconds": c["seconds"], **v}
        for f in (0.0, 0.5, 1.0):
            i = min(int((v["at"] + f * v["seconds"] * v.get("speed", 1)) * 60), len(way) - 3)
            eye, look, car, hd, r = pose(v, way, i, f, p, s, s0)
            fov = along(v.get("fov"), f, 50)
            im = R.picture(tuple(eye), tuple(look), fov, w, h)
            z = look / np.linalg.norm(look)
            x = np.cross(z, [0, 0, 1.0])
            x /= np.linalg.norm(x)
            y = np.cross(x, z)
            k = h / 2 / np.tan(np.radians(fov) / 2)
            pts = [car + r * a + hd * b + np.array([0, 0, q]) for q in (0.1, 1.2) for a, b in ((-0.95, -2.2), (0.95, -2.2), (0.95, 2.2), (-0.95, 2.2))]
            q = [((e @ x) / (e @ z) * k + w / 2, h / 2 - (e @ y) / (e @ z) * k) if e @ z > 0.1 else None for e in (np.array(t) - eye for t in pts)]
            dr = ImageDraw.Draw(im)
            for a, b in [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]:
                if q[a] and q[b]:
                    dr.line([q[a], q[b]], fill=(255, 0, 0) if a >= 4 else (255, 160, 0), width=2)
            low = eye[2] - R.ground(eye[0], eye[1])
            pics.append((f"{v.get('name', '')} {f:.1f}  {way[i, 3]:.0f} km/h  eye {low:.1f} m over ground", im))
    render.sheet(pics, out, 3)


if __name__ == "__main__":
    main(*sys.argv[1:])
