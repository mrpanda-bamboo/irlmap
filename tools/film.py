"""A short film of a finished track, taken in the game (minimised and muted) and joined with ffmpeg:
py tools/film.py <track> <seconds> <out.mp4> [from=<m>] [speed=<m/s>] [high=<m>] [line=x,y;x,y;...] [stills=<folder>]
The camera flies along the road (road tracks: irlmap_road.json; areas: the way through the street network along
line=). Frames go to a temporary folder and are deleted afterwards."""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import tour  # noqa: E402
from irlmap import ac, network  # noqa: E402

FPS = 60          # (24 looked like stuttering)


def path(d, line):
    """Points (x east, y north, z up) along the way."""
    if not line:
        p = np.array(json.loads((d / "data/irlmap_road.json").read_text(encoding="utf-8"))["pts"], float)
        return np.column_stack([p[:, 0], -p[:, 2], p[:, 1]])
    net = network.load(d)
    pts = [tuple(map(float, q.split(","))) for q in line.split(";")]
    out = []
    for a, b in zip(pts[:-1], pts[1:]):
        r = net.route(net.nearest(*a)[0], net.nearest(*b)[0])
        out.append(np.asarray(net.line(r)[0], float)[:, :3])
    return np.concatenate(out)


def smooth(v, n):
    k = np.hanning(2 * n + 3)
    k /= k.sum()
    p = np.pad(v, ((n + 1, n + 1), (0, 0)), mode="edge")
    return np.column_stack([np.convolve(p[:, c], k, "valid") for c in range(v.shape[1])])


def frames(P, seconds, start, speed, high):
    keep = np.r_[True, np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1) > 0.05]
    P = P[keep]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))]
    at = np.arange(0, s[-1], 1.0)
    Q = np.column_stack([np.interp(at, s, P[:, c]) for c in range(3)])
    eye, aim = smooth(Q, 14), smooth(Q, 25)
    shots = []
    for i in range(int(seconds * FPS)):
        m = start + i * speed / FPS
        if m + 45 >= len(Q):
            break
        a = np.array([np.interp(m, at, eye[:, c]) for c in range(3)]) + (0, 0, high)
        b = np.array([np.interp(m + 40, at, aim[:, c]) for c in range(3)]) + (0, 0, high * 0.35)
        look = ((b - a) / np.linalg.norm(b - a)).tolist()
        a = a.tolist()
        shots.append({"name": f"f{i:05d}", "pos": [round(a[0], 3), round(a[2], 3), round(-a[1], 3)],
                      "look": [round(look[0], 5), round(look[2], 5), round(-look[1], 5)], "fov": 62,
                      "settle": 4.0 if i == 0 else 0.03})
    return shots


def main(track, seconds, out, *opts):
    o = dict(a.split("=", 1) for a in opts)
    d = ac.tracks_dir() / track
    shots = frames(path(d, o.get("line")), float(seconds), float(o.get("from", 0)), float(o.get("speed", 22)),
                   float(o.get("high", 5)))
    print(f"{len(shots)} frames", flush=True)
    f = d / "irlmap_shots.json"
    full = f.read_text(encoding="utf-8") if f.exists() else None
    tmp = Path(tempfile.mkdtemp(prefix="irlmap_film_"))
    keep, tour.SHOTS = tour.SHOTS, tmp
    f.write_text(json.dumps(shots), encoding="utf-8")
    try:
        tour.shoot(track, tag="film", timeout=float(o.get("timeout", 3600)))
        if "stills" in o:                      # (every third second as a photo)
            Path(o["stills"]).mkdir(parents=True, exist_ok=True)
            for f_ in sorted((tmp / track / "film").glob("*.jpg"))[::3 * FPS]:
                shutil.copy2(f_, Path(o["stills"]) / f"{track}_{Path(out).stem}_{f_.name}")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", str(FPS), "-i", str(tmp / track / "film/f%05d.jpg"),
                        "-vf", "scale=2560:-2:flags=area", "-c:v", "libx264", "-crf", "18", "-preset", "slow", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", "-map_metadata", "-1", str(out)], check=True)
        print(out, Path(out).stat().st_size // 1024, "KB")
    finally:
        tour.SHOTS = keep
        if full is None:
            f.unlink(missing_ok=True)
        else:
            f.write_text(full, encoding="utf-8")
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
