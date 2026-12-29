"""The film's music, made from nothing but numbers (no samples, no rights of others):

    py tools/filmmusic.py <plan.json> <out.wav>

plan.json: {"parts": [[bars, kind], ...]}, 120 beats a minute, a bar is 2 s. Kinds: "words" (a boom on every bar, low drone),
"rise" (build up), "drop" (everything), "wide" (mountains: slow, open), "groove" (calm middle part), "end" (last hit)."""

import json
import sys
import wave
from pathlib import Path

import numpy as np

SR = 48000
BEAT = 0.5
BAR = 4 * BEAT
rng = np.random.default_rng(5)
# D minor: Dm, B flat, F, C (two bars each)
CHORDS = [(38, (50, 57, 62, 65, 69)), (34, (46, 58, 62, 65, 70)), (41, (53, 57, 60, 65, 69)), (36, (48, 55, 60, 64, 67))]


def hz(n):
    return 440.0 * 2 ** ((n - 69) / 12)


def saw(f, n, cut, detune=0.0, phase=0.0, res=0.0):
    """A saw wave made of its harmonics, so the filter (cut: Hz per sample, or a number) is exact and nothing aliases."""
    t = np.arange(n) / SR
    out = np.zeros(n)
    f = f * 2 ** (detune / 1200)
    cut = np.broadcast_to(np.asarray(cut, float), (n,))
    for h in range(1, min(int(16000 / f), 60) + 1):
        fh = f * h
        if fh > cut.max() * 4:
            break
        g = 1 / np.sqrt(1 + (fh / cut) ** 6)
        if res:
            g = g * (1 + res * np.exp(-((fh / cut - 1) / 0.25) ** 2))
        out += g * np.sin(2 * np.pi * fh * t + phase * h) / h
    return out * 0.6


def env(n, a, d, s=0.0, r=0.02, hold=0.0):
    t = np.arange(n) / SR
    e = np.minimum(t / max(a, 1e-4), 1) * (s + (1 - s) * np.exp(-np.maximum(t - a - hold, 0) / d))
    return e * np.minimum((n - np.arange(n)) / (r * SR), 1)


def noise(n, lo, hi):
    x = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SR)
    x *= 1 / np.sqrt(1 + (lo / np.maximum(f, 1)) ** 6) / np.sqrt(1 + (f / hi) ** 6)
    y = np.fft.irfft(x, n)
    return y / (np.std(y) + 1e-9) * 0.25


def kick():
    n = int(0.42 * SR)
    t = np.arange(n) / SR
    f = 47 + 130 * np.exp(-t / 0.028)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.15) + noise(n, 2000, 9000) * np.exp(-t / 0.004) * 0.5


def clap():
    n = int(0.35 * SR)
    t = np.arange(n) / SR
    e = sum(np.where(t >= d, np.exp(-(t - d) / 0.012), 0) for d in (0, 0.011, 0.023)) + np.where(t > 0.03, 0.8 * np.exp(-(t - 0.03) / 0.09), 0)
    return noise(n, 900, 7500) * e + np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.05) * 0.35


def hat(length):
    n = int(length * 3 * SR)
    return noise(n, 7500, 15000) * np.exp(-np.arange(n) / SR / length)


def boom(length=3.0):
    """Deep hit with a long tail."""
    n = int(length * SR)
    t = np.arange(n) / SR
    f = 34 + 60 * np.exp(-t / 0.09)
    low = np.tanh(1.8 * np.sin(2 * np.pi * np.cumsum(f) / SR)) * np.exp(-t / 0.75)
    return low * 0.9 + noise(n, 60, 900) * np.exp(-t / 0.35) * 0.9 + noise(n, 1500, 9000) * np.exp(-t / 0.09) * 0.4


def riser(length):
    n = int(length * SR)
    u = np.linspace(0, 1, n)
    a = sum(noise(n, lo, lo * 3) * np.exp(-((u - c) / 0.22) ** 2) for lo, c in ((400, 0.1), (900, 0.4), (2000, 0.7), (4500, 1.0)))
    tone = np.sin(2 * np.pi * np.cumsum(hz(50) * 2 ** (2 * u ** 1.5)) / SR) * 0.10
    return (a + tone) * u ** 2.2


class Track:
    def __init__(self, seconds):
        self.n = int(seconds * SR)
        self.x = np.zeros((2, self.n))

    def add(self, y, at, g=1.0, pan=0.0):
        i = int(round(at * SR))
        if i >= self.n:
            return
        y = y[: self.n - i]
        self.x[0, i:i + len(y)] += y * g * np.sqrt((1 - pan) / 2) * 1.414
        self.x[1, i:i + len(y)] += y * g * np.sqrt((1 + pan) / 2) * 1.414


def reverb(x, seconds, bright, wet):
    n = int(seconds * 2 * SR)
    t = np.arange(n) / SR
    size = 1 << int(np.ceil(np.log2(x.shape[1] + n)))
    out = np.zeros_like(x)
    for c in range(2):
        ir = noise(n, 180, bright) * np.exp(-t * 3.0 / seconds) * np.minimum(t / 0.012, 1)
        ir /= np.sqrt((ir ** 2).sum())
        out[c] = np.fft.irfft(np.fft.rfft(x[c], size) * np.fft.rfft(ir, size), size)[: x.shape[1]]
    return x + out * wet


def make(parts):
    bars = sum(b for b, _ in parts)
    T = bars * BAR + 1.5
    drums, bass, keys, pads, fx = (Track(T) for _ in range(5))
    K, C, H, O = kick(), clap(), hat(0.022), hat(0.10)
    duck = np.ones(int(T * SR))
    kinds = [k for b, k in parts for _ in range(b)]
    for k, kind in enumerate(kinds):
        t0 = k * BAR
        root, notes = CHORDS[(k // 2) % 4]
        first = k == 0 or kinds[k - 1] != kind
        nxt = kinds[k + 1] if k + 1 < bars else ""
        pos = k - next(i for i in range(k, -1, -1) if i == 0 or kinds[i - 1] != kind)
        if kind == "end":
            if first:
                fx.add(boom(4.0), t0, 0.9)
                n = int((T - t0) * SR)
                for j, m in enumerate(CHORDS[0][1]):
                    for d in (-9, 8):
                        pads.add(saw(hz(m), n, 2600 * np.exp(-np.arange(n) / SR / 1.6) + 250, d, rng.uniform(0, 6)) * env(n, 0.01, 1.8, 0.0, 0.8), t0, 0.12, d / 14)
                bass.add(saw(hz(38), n, 300) * env(n, 0.01, 1.8, 0, 0.8), t0, 0.5)
            continue
        kicks = {"words": (), "rise": (0, 1, 2, 3) if pos >= 1 else (0, 2), "drop": (0, 1, 2, 3), "wide": (0, 2.5), "groove": (0, 1.5, 2.5)}[kind]
        for b in kicks:
            drums.add(K, t0 + b * BEAT, 0.95 if kind == "drop" else 0.72)
            i = int((t0 + b * BEAT) * SR)
            m = int(0.30 * SR)
            duck[i:i + m] = np.minimum(duck[i:i + m], (0.25 + 0.75 * np.linspace(0, 1, m) ** 1.4)[: len(duck[i:i + m])])
        if kind in ("drop", "wide", "groove"):
            for b in ((1, 3) if kind != "wide" else (2,)):
                drums.add(C, t0 + b * BEAT, 0.55)
        if kind in ("drop", "groove"):
            for q in range(16):
                if kind == "drop" or q % 2 == 0:
                    drums.add(H, t0 + q * BEAT / 4 + (0.012 if q % 2 else 0), 0.30 * (1.0 if q % 4 == 2 else 0.55), 0.25)
            for b in range(4):
                if kind == "drop":
                    drums.add(O, t0 + (b + 0.5) * BEAT, 0.20, -0.2)
        if kind == "rise":
            steps = 4 if pos == 0 else 8 if nxt == "rise" else 16
            for q in range(steps):
                drums.add(C, t0 + q * BAR / steps, 0.10 + 0.25 * (pos + q / steps) / 3)
        if nxt and nxt != kind and nxt in ("drop", "wide", "end") and kind != "rise":
            fx.add(riser(BAR), t0, 0.55)
        if first and kind == "rise":
            many = next((i for i in range(k, bars) if kinds[i] != "rise"), bars) - k
            fx.add(riser(many * BAR), t0, 0.8)
        if first and kind in ("drop", "wide", "groove") and k:
            fx.add(boom(3.0), t0, 0.75 if kind != "groove" else 0.35)
            fx.add(noise(int(2.5 * SR), 5000, 14000) * env(int(2.5 * SR), 0.002, 0.7), t0, 0.30, 0.1)
        if kind == "words":
            fx.add(boom(2.6), t0, 0.85)
            n = int(BAR * SR) + 4000
            bass.add(saw(hz(26), n, 170 + 40 * pos) * env(n, 0.25, 9, 0.9, 0.08), t0, 0.40 + 0.05 * pos)
            for q in range(8):               # a clock that comes closer
                drums.add(H, t0 + q * BEAT / 2, 0.07 + 0.05 * pos, 0.4 if q % 2 else -0.4)
            for m in (62, 69):
                pads.add(saw(hz(m), n, 500 + 250 * pos, 6 if m == 62 else -6) * env(n, 0.5, 9, 0.9, 0.08), t0, 0.05 + 0.02 * pos, 0.3 if m == 62 else -0.3)
            continue
        # bass: eighths, driving in the drop
        rhythm = {"drop": range(8), "groove": (0, 3, 6), "wide": (0,), "rise": range(8)}[kind]
        for q in rhythm:
            n = int((BEAT / 2 * (0.92 if kind in ("drop", "rise") else 1.4) if kind != "wide" else BAR) * SR)
            if kind == "wide":
                y = (saw(hz(root), n, 260) + 0.7 * np.sin(2 * np.pi * hz(root) * np.arange(n) / SR)) * env(n, 0.03, 9, 0.8, 0.05)
            else:
                top = 520 if kind == "groove" else 1100 if kind == "drop" else 300 + 500 * (pos + q / 8) / 3
                c = 160 + top * np.exp(-np.arange(n) / SR / 0.09)
                y = (saw(hz(root), n, c, -6, res=0.6) + saw(hz(root), n, c, 6, 1.0) + 0.9 * np.sin(2 * np.pi * hz(root) * np.arange(n) / SR)) * env(n, 0.004, 0.35, 0.4, 0.015)
            bass.add(y, t0 + q * BEAT / 2, 0.42 if kind == "drop" else 0.34)
        # chords
        n = int(BAR * SR) + 6000
        up = {"drop": 2600, "wide": 1700, "groove": 900, "rise": 500 + 700 * pos}[kind]
        for j, m in enumerate(notes):
            for d in (-11, 0, 10):
                pads.add(saw(hz(m), n, up, d + j, rng.uniform(0, 6)) * env(n, 0.03 if kind == "drop" else 0.25, 9, 0.85, 0.12), t0,
                         {"drop": 0.050, "wide": 0.060, "groove": 0.036, "rise": 0.034}[kind], np.clip(d / 12, -0.9, 0.9))
        # a figure in sixteenths
        fig = (0, 2, 4, 2, 3, 4, 2, 1) if (k // 4) % 2 == 0 else (4, 3, 2, 4, 1, 3, 2, 0)
        if kind != "wide":
            for q in range(16):
                m = notes[fig[q % 8]] + 12
                n2 = int(0.20 * SR)
                op = {"drop": 3800, "groove": 1500, "rise": 600 + 2600 * (pos + q / 16) / 3}[kind]
                y = saw(hz(m), n2, 300 + op * np.exp(-np.arange(n2) / SR / 0.05), 4) * env(n2, 0.002, 0.07, 0.0, 0.02)
                keys.add(y, t0 + q * BEAT / 4, (0.17 if kind == "drop" else 0.12) * (1.0 if q % 4 == 0 else 0.72), 0.45 if q % 2 else -0.45)
        # a tune over the drop and the mountains
        if kind in ("drop", "wide"):
            tune = {0: ((0, 74, 3), (3, 77, 1)), 1: ((0, 76, 2), (2, 72, 2)), 2: ((0, 74, 3), (3, 70, 1)), 3: ((0, 72, 4),),
                    4: ((0, 77, 3), (3, 81, 1)), 5: ((0, 79, 2), (2, 77, 2)), 6: ((0, 76, 3), (3, 72, 1)), 7: ((0, 74, 4),)}[k % 8]
            for b, m, l in tune:
                n2 = int((l * BEAT + 0.25) * SR)
                y = sum(saw(hz(m), n2, 2400 if kind == "drop" else 1500, d, d) for d in (-7, 6)) * env(n2, 0.03, 2.0, 0.6, 0.2)
                keys.add(y, t0 + b * BEAT, 0.085 if kind == "drop" else 0.10)
    bass.x *= duck
    pads.x *= 0.35 + 0.65 * duck
    keys.x = reverb(keys.x, 1.6, 6000, 0.45)
    pads.x = reverb(pads.x, 2.8, 5000, 0.55)
    fx.x = reverb(fx.x, 3.2, 4000, 0.35)
    drums.x = reverb(drums.x, 0.5, 8000, 0.12)
    mix = drums.x * 0.9 + bass.x * 0.5 + keys.x * 1.5 + pads.x * 1.6 + fx.x * 0.7
    level = np.repeat([{"words": 0.62, "rise": 0.72, "groove": 0.80, "wide": 0.92}.get(k, 1.0) for k in kinds] + [1.0], int(BAR * SR))
    level = np.convolve(np.pad(level, 600, mode="edge"), np.ones(1200) / 1200, mode="same")[600:600 + mix.shape[1]]
    mix = mix * np.pad(level, (0, max(0, mix.shape[1] - len(level))), mode="edge")[: mix.shape[1]]
    mix = np.tanh(mix / np.percentile(np.abs(mix), 99.7) * 0.7) / 0.7 * 0.85
    fade = np.minimum((T * SR - np.arange(mix.shape[1])) / (1.2 * SR), 1)
    return mix * np.clip(fade, 0, 1)


def save(path, x):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2), w.setsampwidth(2), w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").T.tobytes())


if __name__ == "__main__":
    plan = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    x = make([tuple(p) for p in plan["parts"]])
    save(sys.argv[2], x)
    print(f"{sys.argv[2]}: {x.shape[1] / SR:.1f} s")
