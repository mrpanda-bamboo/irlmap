"""The sound of a film: music (tools/filmmusic.py) and, under every shot, the engine of the car in it (tools/enginesound.py)
as it was driven in the recording, with wind and rain. Without the game.

    py tools/filmsound.py <edit.json> <scenes.json> <out.wav>

edit.json as for tools/cutfilm.py, and "music": [[bars, kind], ...]; a shot may say "engine": {"car", "event", "gain"} or false,
"rev": [[seconds, rpm, gas], ...] (an engine over a black picture), "rain": [[seconds, 0..1], ...], "also": more cars.
"bpm" and "key" (half tones) change the music, "style" takes tools/filmbeats.py for it ("phonk", "house"), "music_gain": 0 leaves it out.
"engines": [{"car", "from", "to", "curve": [[second of the film, rpm, gas], ...], "gain", "air"}, ...] = one engine that runs on through the
cuts, whatever the camera does; the shots under it make no engine sound of their own. Works for tools/shorts.py too."""

import json
import subprocess
import sys
import tempfile
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import filmbeats  # noqa: E402
import filmmusic as fm  # noqa: E402

SR, FPS, LEAD = fm.SR, 60, 40
TMP = Path(tempfile.gettempdir()) / "irlmap_film"
BANKS = {"nohesi_realistic_porsche_gt3rs_vlct": "ks_porsche_911_gt3_rs"}     # (its own bank needs more than ours can give)
GEARS = (0, 55, 88, 122, 158, 196, 240)                                       # km/h at 8000 rpm, where no rpm was recorded


def length(s):
    return s.get("launcher") or s.get("end") or s.get("logo") or s["seconds"]


def scene_of(film, shot):
    """The drive a shot shows: (settings, folder, second at which the view starts, moments per picture)."""
    name = shot["scene"]
    for q, c in film["scenes"].items():
        if q == name:
            return {**film, **c}, q, 0.0, 1
        for v in c.get("views", []):
            if f"{q}_{v['name']}" == name:
                return {**film, **c, **v}, q, v.get("at", 0.0), v.get("speed", 1)
    raise KeyError(name)


def driven(folder, start, speed, seconds):
    """rpm, gas and km/h at every engine step (1024 samples) of a shot."""
    n = int(np.ceil(seconds * SR / 1024)) + 1
    at = LEAD + start * FPS + np.arange(n) * 1024 / SR * FPS * speed
    log = TMP / folder / "drive.txt"
    if log.exists():
        d = np.loadtxt(log)
        d = np.stack([np.interp(at, np.arange(len(d)), d[:, k]) for k in (0, 1, 3)], 1)
        return d[:, 0], np.clip(0.25 + 0.75 * d[:, 1], 0, 1), d[:, 2]
    way = np.loadtxt(TMP / folder / "way.txt")[:, :3]
    v = np.linalg.norm(np.diff(way, axis=0), axis=1) * 3.6 / 0.015
    v = np.convolve(np.pad(v, 10, mode="edge"), np.ones(21) / 21, mode="valid")
    v = np.interp(at, np.arange(len(v)), v)
    g = np.searchsorted(np.array(GEARS[1:]) * 0.86, v.mean()) + 1
    return np.maximum(8000 * v / GEARS[min(g, 6)], 1000), np.clip(0.55 + np.gradient(v) * 1.5, 0.15, 1), v


def engine(car, event, rpm, gas, tag):
    out, curve = TMP / f"sound_{tag}.wav", TMP / f"sound_{tag}.txt"
    curve.write_text("\n".join(f"{r:.1f} {g:.3f}" for r, g in zip(rpm, gas)))
    done = subprocess.run([sys.executable, str(Path(__file__).with_name("enginesound.py")), BANKS.get(car, car), event, str(curve), str(out)],
                          capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(f"{car}: {done.stderr or done.stdout}")
    skip = int(done.stdout.split("skip")[1])
    with wave.open(str(out)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, w.getnchannels()).T / 32768.0
    x = x[:2, skip:]
    return x / (np.sqrt((x ** 2).mean()) + 1e-6) * 0.16


def shot_sound(job):
    film, k, s = job
    n = int(length(s) * SR)
    out = np.zeros((2, n))
    def put(y, g=1.0):
        m = min(n, y.shape[1])
        out[:, :m] += y[:, :m] * g
    steps = np.arange(int(np.ceil(n / 1024)) + 1) * 1024 / SR
    if s.get("rev"):
        r = np.array(s["rev"]["curve"], float)
        put(engine(s["rev"]["car"], "engine_ext", np.interp(steps, r[:, 0], r[:, 1]), np.interp(steps, r[:, 0], r[:, 2]), k), s["rev"].get("gain", 1))
    elif "scene" in s and s.get("engine") is not False:
        c, folder, start, speed = scene_of(film, s)
        rpm, gas, v = driven(folder, start + s.get("from", 0), speed, length(s))
        say = s.get("engine") or {}
        near = np.interp(np.arange(n) / n, (0, 1), say["gain"] if isinstance(say.get("gain"), list) else (say.get("gain", 1),) * 2)
        event = say.get("event") or ("engine_int" if c.get("cam") in ("hood", "cockpit") else "engine_ext")
        y = engine(say.get("car", c["car"]), event, rpm, gas, k)
        m = min(n, y.shape[1])
        out[:, :m] += y[:, :m] * near[:m]
        for o in s.get("also", []):          # other cars in the picture: {"car", "gain", "rpm": times the own}
            put(engine(o["car"], "engine_ext", np.minimum(rpm * o.get("rpm", 1), o.get("top", 8800)), gas, f"{k}_{o['car']}"), o.get("gain", 0.4))
        air = np.interp(np.arange(n) / SR, steps, np.clip(v / 100, 0, 1.4) ** 1.5)
        put(np.stack([fm.noise(n, 120, 700), fm.noise(n, 120, 700)]) * air * 0.10)
    if s.get("rain"):
        r = np.array(s["rain"], float)
        put(np.stack([fm.noise(n, 700, 9000), fm.noise(n, 700, 9000)]) * np.interp(np.arange(n) / SR, r[:, 0], r[:, 1]) * 0.22)
    ramp = np.minimum(np.minimum(np.arange(n), n - 1 - np.arange(n)) / (0.03 * SR), 1)
    return out * ramp


def running(k, r):
    """An engine that runs on through the cuts: (first sample, sound)."""
    n = int((r["to"] - r["from"]) * SR)
    steps = r["from"] + np.arange(int(np.ceil(n / 1024)) + 1) * 1024 / SR
    c = np.array(r["curve"], float)
    x = engine(r["car"], r.get("event", "engine_ext"), np.interp(steps, c[:, 0], c[:, 1]), np.interp(steps, c[:, 0], c[:, 2]), f"run{k}")[:, :n]
    n = x.shape[1]
    e = np.sqrt(np.convolve(np.pad((x ** 2).mean(0)[::48], 300, mode="edge"), np.ones(601) / 601, mode="valid")) + 1e-4      # one loudness all the way
    x = x * (0.16 / np.interp(np.arange(n) / 48, np.arange(len(e)), e)) * r.get("gain", 1)
    x += np.stack([fm.noise(n, 120, 700), fm.noise(n, 120, 700)]) * r.get("air", 0.1)
    i = np.arange(n) / SR
    return int(r["from"] * SR), x * np.minimum(np.minimum(i / 0.08, (n / SR - i) / r.get("out", 0.4)), 1)


def main(edit, scenes, out):
    e = json.loads(Path(edit).read_text(encoding="utf-8"))
    film = json.loads(Path(scenes).read_text(encoding="utf-8"))
    fm.rng = np.random.default_rng(5)
    fm.BEAT = 60 / e.get("bpm", 120)
    fm.BAR = 4 * fm.BEAT
    key = 2 ** (e.get("key", 0) / 12)                                  # half tones up or down
    hz = fm.hz
    fm.hz = lambda n: hz(n) * key
    if e.get("style"):
        music = filmbeats.make(e["style"], [tuple(p) for p in e["music"]], e.get("bpm", 120))
    else:
        music = fm.make([tuple(p) for p in e["music"]])
    f = np.fft.rfftfreq(music.shape[1], 1 / SR) * (not e.get("style"))  # a little more air above 3.5 kHz
    music = np.fft.irfft(np.fft.rfft(music, axis=1) * (1 + 0.8 * f ** 2 / (f ** 2 + 3500.0 ** 2)), music.shape[1], axis=1)
    fm.rng = np.random.default_rng(11)
    total = sum(int(length(s) * SR) for s in e["shots"])
    at = 0.0
    for s in e["shots"]:
        if any(r["from"] - 0.05 < at + length(s) / 2 < r["to"] for r in e.get("engines", [])):
            s["engine"] = False
        at += length(s)
    with ThreadPoolExecutor(6) as pool:
        parts = list(pool.map(shot_sound, [(film, k, s) for k, s in enumerate(e["shots"])]))
    cars = np.concatenate(parts, axis=1)[:, :total]
    for k, r in enumerate(e.get("engines", [])):
        i, y = running(k, r)
        m = min(total - i, y.shape[1])
        cars[:, i:i + m] += y[:, :m]
    at = 0
    for s in e["shots"]:                                              # single sounds: "whoosh": [seconds in the shot, ...], "click": the same
        for name, gain in (("whoosh", 0.5), ("click", 0.8)):
            for t in s.get(name, []):
                y = getattr(filmbeats, name)()
                i = max(at + int((t - (0.3 if name == "whoosh" else 0)) * SR), 0)
                m = min(total - i, y.shape[1])
                cars[:, i:i + m] += y[:, :m] * gain
        at += int(length(s) * SR)
    loud = np.sqrt(np.convolve((cars ** 2).mean(0)[::48], np.ones(400) / 400, mode="same"))
    under = 1 - 0.42 * np.clip(np.interp(np.arange(total) / 48, np.arange(len(loud)), loud) / 0.12, 0, 1)    # the music steps back a little
    mix = cars * e.get("cars", 1.0)
    m = 0 if e.get("music_gain") == 0 else min(total, music.shape[1])
    mix[:, :m] += music[:, :m] * under[:m] * e.get("music_gain", 0.62)
    mix = np.tanh(mix * 1.05) / 1.05
    fm.save(out, mix * min(1.0, 0.93 / np.abs(mix).max()))
    print(f"{out}: {total / SR:.1f} s, music {m / SR:.1f} s")


if __name__ == "__main__":
    main(*sys.argv[1:])
