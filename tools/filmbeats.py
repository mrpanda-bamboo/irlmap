"""Music for the short films, made from nothing but numbers (no samples, no rights of others):

    py tools/filmbeats.py <style> <bpm> <out.wav> "2 intro,4 drop,1 end"

Styles: "phonk" (cowbell tune, distorted 808, hard drums: races) and "house" (warm electric piano, round bass, a plucked
tune with echoes: places). Parts: "intro" (thin, muffled), "build" (snare roll, sweep), "drop" (everything), "break" (no
kick, open) and "end" (last hit, rings out). Used by tools/filmsound.py: "style" in the edit file."""

import sys

import numpy as np

import filmmusic as fm

SR = fm.SR


def band(x, lo, hi, order=4):
    """The part of a sound between two frequencies."""
    X = np.fft.rfft(x)
    f = np.maximum(np.fft.rfftfreq(x.shape[-1], 1 / SR), 1)
    return np.fft.irfft(X / np.sqrt(1 + (lo / f) ** (2 * order)) / np.sqrt(1 + (f / hi) ** (2 * order)), x.shape[-1])


def drive(x, g):
    return np.tanh(x * g) / np.tanh(g)


def secs(s):
    return np.arange(int(s * SR)) / SR


def kick(hard):
    t = secs(0.36 if hard else 0.40)
    f = (52 if hard else 48) + (190 if hard else 120) * np.exp(-t / (0.022 if hard else 0.03))
    y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / (0.13 if hard else 0.16))
    y += fm.noise(len(t), 2500, 9000) * np.exp(-t / 0.003) * (0.8 if hard else 0.3)
    y = drive(y, 3.2 if hard else 1.4)
    return y * np.minimum((len(t) - np.arange(len(t))) / (0.02 * SR), 1)


def clap():
    t = secs(0.40)
    e = sum(np.where(t >= d, np.exp(-(t - d) / 0.008), 0) for d in (0, 0.010, 0.021)) + np.where(t > 0.028, np.exp(-(t - 0.028) / 0.085), 0)
    return band(fm.noise(len(t), 700, 9000) * e, 900, 8000, 2)


def snare():
    t = secs(0.25)
    return fm.noise(len(t), 1400, 9500) * np.exp(-t / 0.07) + np.sin(2 * np.pi * (185 + 60 * np.exp(-t / 0.01)) * t) * np.exp(-t / 0.05) * 0.6


def hat(length):
    t = secs(length * 4)
    metal = sum(np.sign(np.sin(2 * np.pi * f * t)) for f in (3140, 4370, 5510, 6260, 8110, 9730)) / 6
    return band(metal * 0.5 + fm.noise(len(t), 7000, 16000), 7200, 15500, 3) * np.exp(-t / length)


def shaker():
    t = secs(0.09)
    return fm.noise(len(t), 5000, 12000) * np.sin(np.pi * np.minimum(t / 0.09, 1)) ** 2


def cowbell(note, length=0.32):
    """Two square waves a rough fifth apart through a narrow band: the bell of an 808, tuned."""
    t = secs(length)
    f = fm.hz(note)
    y = sum(sum(np.sin(2 * np.pi * f * r * h * t) / h for h in range(1, 16, 2) if f * r * h < 15000) for r in (1.0, 1.4983))
    y = band(y, f * 0.8, min(f * 7, 9000), 2)
    e = 0.55 * np.exp(-t / 0.028) + 0.45 * np.exp(-t / 0.13)
    return drive(y * e * 0.9, 1.8) * np.minimum((len(t) - np.arange(len(t))) / (0.01 * SR), 1)


def sub(note, length, to=None):
    """A deep, distorted bass note, sliding to another one at its end."""
    t = secs(length)
    n = np.full(len(t), float(note))
    if to is not None:
        n += (to - note) * np.clip((t - length * 0.62) / (length * 0.22), 0, 1)
    p = 2 * np.pi * np.cumsum(fm.hz(n) * (1 + 0.8 * np.exp(-t / 0.012))) / SR
    y = drive(np.sin(p) + 0.22 * np.sin(2 * p), 3.6)
    y = 0.8 * y + 0.2 * band(drive(np.sin(p), 14), 90, 2600, 1)              # (heard on a phone's speaker too)
    return y * np.minimum(t / 0.004, 1) * np.exp(-t / 1.1) * np.minimum((len(t) - np.arange(len(t))) / (0.018 * SR), 1)


def keys(note, length, bright=1.0):
    """An electric piano: a sine bent by another one, with a short bell at the start."""
    t = secs(length)
    f = fm.hz(note)
    bend = np.sin(2 * np.pi * f * t) * 1.5 * bright * np.exp(-t / 0.5) + np.sin(2 * np.pi * f * 14 * t) * 0.16 * bright * np.exp(-t / 0.05)
    y = np.sin(2 * np.pi * f * t + bend) + 0.35 * np.sin(2 * np.pi * f * 1.003 * t + bend * 0.6)
    return y * np.minimum(t / 0.004, 1) * np.exp(-t / 1.2) * np.minimum((len(t) - np.arange(len(t))) / (0.05 * SR), 1)


def pluck(note, length=0.5, bright=3200):
    t = secs(length)
    f = fm.hz(note)
    y = np.zeros(len(t))
    for h in range(1, 24):
        if f * h > 14000:
            break
        y += np.sin(2 * np.pi * f * h * t + h) / h * np.exp(-t * (3 + f * h / bright * 9)) * (1 if h % 2 else 0.6)
    return y * np.minimum(t / 0.002, 1) * np.minimum((len(t) - np.arange(len(t))) / (0.03 * SR), 1)


def pad(note, length, cut):
    n = int(length * SR)
    y = sum(fm.saw(fm.hz(note), n, cut, d, d * 1.7) for d in (-9, 2, 10))
    return y * np.minimum(np.arange(n) / (0.12 * SR), 1) * np.minimum((n - np.arange(n)) / (0.12 * SR), 1)


def echo(x, step, back, times=5, lo=300, hi=5200):
    """Echoes that go from side to side and get duller."""
    out, y, d = x.copy(), x, int(step * SR)
    for k in range(times):
        y = np.pad(y, ((0, 0), (d, 0)))[:, : x.shape[1]][::-1] * back
        y = band(y, lo, hi, 1)
        out += y
    return out


def pump(n, kicks, depth, length):
    duck = np.ones(n)
    m = int(length * SR)
    curve = (1 - depth) + depth * np.linspace(0, 1, m) ** 1.6
    for at in kicks:
        i = int(at * SR)
        if i < n:
            duck[i:i + m] = np.minimum(duck[i:i + m], curve[: n - i])
    return duck


def sweep(length, up=True):
    y = fm.riser(length)
    return y if up else y[::-1]


def crash(length=2.2):
    t = secs(length)
    return fm.noise(len(t), 3500, 14000) * np.exp(-t / 0.55) + fm.noise(len(t), 200, 1200) * np.exp(-t / 0.12) * 0.5


def phonk(parts, bpm):
    beat = 60 / bpm
    bar, six = 4 * beat, beat / 4
    kinds = [k for n, k in parts for _ in range(n)]
    T = len(kinds) * bar + 1.5
    dr, ba, be, fx, pa = (fm.Track(T) for _ in range(5))
    K, C, S, H, O = kick(True), clap(), snare(), hat(0.020), hat(0.075)
    kicks = []
    roots = (42, 42, 38, 40)                                                  # F sharp minor: i i VI VII
    # the tune: (sixteenth, half tones above F sharp 5); two bars, the second answers
    tune = (((0, 12), (3, 12), (6, 15), (8, 14), (11, 12), (14, 10)), ((0, 12), (3, 12), (6, 10), (8, 7), (10, 8), (12, 10), (14, 7)))
    bells = {}
    for k, kind in enumerate(kinds):
        t0, first = k * bar, k == 0 or kinds[k - 1] != kind
        nxt = kinds[k + 1] if k + 1 < len(kinds) else ""
        root = roots[k % 4]
        if kind == "end":
            if first:
                kicks.append(t0)
                dr.add(K, t0, 1.0), dr.add(C, t0, 0.8), fx.add(crash(2.6), t0, 0.5), fx.add(fm.boom(3.0), t0, 0.7)
                ba.add(sub(30, T - t0 - 0.1, 25), t0, 0.9), be.add(cowbell(66 + 12, 0.8), t0, 0.7), be.add(cowbell(66, 0.8), t0, 0.7)
            continue
        if kind in ("drop", "intro") or (kind == "break"):
            for q, m in tune[k % 2]:
                m = 66 + m - 12
                if m not in bells:
                    bells[m] = cowbell(m)
                be.add(bells[m], t0 + q * six, (1.0 if q % 4 == 0 else 0.8) * (0.62 if kind != "drop" else 1.0), 0.12 if q % 2 else -0.12)
                if kind == "drop" and (k // 4) % 2:                            # an octave above, second time round
                    be.add(cowbell(m + 12, 0.2), t0 + q * six, 0.35, 0.3)
        if kind == "drop":
            for q in (0, 4, 8, 12) + ((14,) if k % 2 else ()):
                kicks.append(t0 + q * six), dr.add(K, t0 + q * six, 1.0 if q != 14 else 0.7)
            for q in (4, 12):
                dr.add(C, t0 + q * six, 0.85), dr.add(S, t0 + q * six, 0.40)
            for q in range(16):
                dr.add(H, t0 + q * six, (0.30, 0.16, 0.34, 0.16)[q % 4], 0.25)
            if k % 2:                                                          # a quick roll at the end of the second bar
                for q in range(6):
                    dr.add(H, t0 + 14 * six + q * six / 3, 0.16 + 0.04 * q, -0.25)
            for q in (2, 6, 10, 14):
                dr.add(O, t0 + q * six, 0.34, -0.15)
            for q, l in ((0, 3), (3, 3), (6, 4), (10, 2), (12, 4)):
                ba.add(sub(root - 12, l * six * 0.97, root - 12 + (12 if q == 12 and k % 2 else 0)), t0 + q * six, 0.95)
            pa.add(pad(root + 12, bar + 0.1, 900), t0, 0.05, -0.4), pa.add(pad(root + 19, bar + 0.1, 900), t0, 0.05, 0.4)
        if kind == "break":
            kicks.append(t0), dr.add(K, t0, 0.9), dr.add(C, t0 + 8 * six, 0.8)
            for q in range(0, 16, 2):
                dr.add(H, t0 + q * six, 0.20, 0.25)
            ba.add(sub(root - 12, bar * 0.95), t0, 0.85)
        if kind == "build":
            n = 8 if nxt == "build" else 16
            for q in range(n):
                dr.add(S, t0 + q * bar / n, 0.18 + 0.45 * q / n), dr.add(K, t0 + q * bar / n, 0.25 + 0.3 * q / n) if q % 2 == 0 else None
            be.add(cowbell(78, 0.2), t0, 0.5), be.add(cowbell(78, 0.2), t0 + 2 * beat, 0.5), be.add(cowbell(78, 0.2), t0 + 3 * beat, 0.5)
        if first and kind in ("drop", "break"):
            fx.add(crash(), t0, 0.42), fx.add(fm.boom(2.0), t0, 0.35)
        if nxt in ("drop", "end") and nxt != kind:
            fx.add(sweep(bar), t0, 0.55)
    n = dr.n
    duck = pump(n, kicks, 0.88, min(0.24, beat * 0.9))
    ba.x *= duck
    be.x = echo(be.x, 3 * six, 0.26, 3, 600, 5000) * (0.45 + 0.55 * duck)
    be.x = fm.reverb(be.x, 1.1, 5000, 0.18)
    pa.x = fm.reverb(pa.x * duck, 2.0, 4000, 0.4)
    dr.x, fx.x = fm.reverb(dr.x, 0.45, 8000, 0.08), fm.reverb(fx.x, 2.2, 5000, 0.25)
    muffled = np.repeat([{"intro": 1.0, "build": 0.5}.get(k, 0.0) for k in kinds] + [0.0], int(bar * SR))[:n]
    muffled = np.convolve(np.pad(muffled, (0, n - len(muffled))), np.ones(480) / 480, mode="same")
    tape = np.stack([fm.noise(n, 800, 7000), fm.noise(n, 800, 7000)]) * 0.02
    bells_x = be.x * (1 - muffled) + band(be.x, 250, 1500, 2) * 1.3 * muffled
    mix = dr.x * 0.80 + ba.x * 0.62 + bells_x * 0.30 + pa.x * 0.9 + fx.x * 0.55 + tape
    return master(mix, 1.5, T)


def house(parts, bpm):
    beat = 60 / bpm
    bar, six = 4 * beat, beat / 4
    kinds = [k for n, k in parts for _ in range(n)]
    T = len(kinds) * bar + 2.0
    dr, ba, ke, pl, pa, fx = (fm.Track(T) for _ in range(6))
    K, C, H, O, Q = kick(False), clap(), hat(0.022), hat(0.085), shaker()
    kicks = []
    # A minor: Fmaj9, G6, Am9, Em7: one a bar
    chords = ((41, (57, 60, 64, 67)), (43, (59, 62, 64, 67)), (45, (60, 64, 67, 71)), (40, (59, 62, 67, 71)))
    tune = (((0, 76), (3, 79), (6, 81), (10, 79), (12, 76)), ((2, 74), (4, 76), (7, 79), (10, 76)),
            ((0, 72), (3, 76), (6, 79), (10, 76), (12, 74)), ((2, 71), (4, 74), (7, 76), (10, 74), (14, 71)))
    late = lambda q: six * 0.16 if q % 2 else 0.0                              # (a little swing)
    for k, kind in enumerate(kinds):
        t0, first = k * bar, k == 0 or kinds[k - 1] != kind
        nxt = kinds[k + 1] if k + 1 < len(kinds) else ""
        root, notes = chords[k % 4]
        if kind == "end":
            if first:
                kicks.append(t0)
                dr.add(K, t0, 0.9), fx.add(crash(2.6), t0, 0.35), ba.add(sub(33, 1.6), t0, 0.5)
                for j, m in enumerate((57, 60, 64, 67, 71, 76)):
                    ke.add(keys(m, T - t0 - 0.05, 0.9), t0 + j * 0.018, 0.8, (j - 2.5) / 5)
            continue
        hits = {"drop": ((0, 2.6), (3, 2.6), (6, 3.5), (11, 4)), "break": ((0, 14),), "intro": ((0, 6), (6, 9)), "build": ((0, 3), (4, 3), (8, 3), (12, 3))}[kind]
        for q, l in hits:
            for j, m in enumerate(notes):
                ke.add(keys(m, l * six + 0.25, {"intro": 0.5, "break": 0.8}.get(kind, 1.0)), t0 + q * six + late(q) + j * 0.004, 0.62, (j - 1.5) / 3)
        for j, m in enumerate(notes):
            pa.add(pad(m, bar + 0.15, {"intro": 500, "build": 1100, "drop": 1500, "break": 2200}[kind]), t0, {"break": 0.075}.get(kind, 0.05), (j - 1.5) / 2)
        if kind != "build":
            for q, m in tune[k % 4]:
                pl.add(pluck(m, 0.6, 1600 if kind == "intro" else 3600), t0 + q * six + late(q), 0.55 if kind == "intro" else 0.8, 0.2 if q % 4 else -0.2)
        if kind in ("drop", "build"):
            for b in range(4):
                kicks.append(t0 + b * beat), dr.add(K, t0 + b * beat, 0.95)
        if kind == "drop":
            for b in (1, 3):
                dr.add(C, t0 + b * beat, 0.55)
            for b in range(4):
                dr.add(O, t0 + (b + 0.5) * beat, 0.30, 0.15)
            for q in range(16):
                dr.add(H, t0 + q * six + late(q), (0.06, 0.12, 0.05, 0.14)[q % 4], -0.3), dr.add(Q, t0 + q * six + late(q), 0.10 if q % 4 != 2 else 0.18, 0.35)
            for q, l, up in ((2, 1.6, 0), (3, 1.2, 0), (6, 1.8, 0), (8, 1.2, 12), (10, 1.8, 0), (13, 1, 7), (14, 1.8, 0)):
                ba.add(sub(root - 12 + up, l * six), t0 + q * six + late(q), 0.75 if not up else 0.5)
        elif kind == "break":
            ba.add(sub(root - 12, bar * 0.96), t0, 0.55)
            for q in range(0, 16, 2):
                dr.add(Q, t0 + q * six, 0.14, 0.3)
            dr.add(C, t0 + 2 * beat, 0.35)
        elif kind == "build":
            n = 8 if nxt == "build" else 16
            for q in range(n):
                dr.add(C, t0 + q * bar / n, 0.08 + 0.28 * q / n)
        if first and kind in ("drop", "break") and k:
            fx.add(crash(), t0, 0.28)
        if nxt in ("drop", "end", "break") and nxt != kind:
            fx.add(sweep(bar), t0, 0.40)
    n = dr.n
    duck = pump(n, kicks, 0.75, min(0.30, beat * 0.8))
    ba.x *= pump(n, kicks, 0.9, 0.16)
    ke.x = fm.reverb(ke.x * (0.4 + 0.6 * duck), 1.6, 6000, 0.30)
    pl.x = fm.reverb(echo(pl.x, 3 * six, 0.42, 5), 1.8, 7000, 0.30) * (0.6 + 0.4 * duck)
    pa.x = fm.reverb(pa.x * duck, 2.6, 5000, 0.5)
    dr.x, fx.x = fm.reverb(dr.x, 0.6, 8000, 0.10), fm.reverb(fx.x, 2.6, 5000, 0.35)
    mix = dr.x * 0.72 + ba.x * 0.50 + ke.x * 0.20 + pl.x * 0.36 + pa.x * 1.0 + fx.x * 0.45
    return master(mix, 0.9, T)


def master(mix, push, T):
    """Loud and even, without breaking: bass in the middle, soft limit, the end fades."""
    low = band(mix.mean(0), 5, 110, 2)
    mix = np.stack([band(c, 110, 20000, 2) for c in mix])
    f = np.maximum(np.fft.rfftfreq(mix.shape[1], 1 / SR), 1)                  # (most people hear this on a phone: more middle and top, less floor)
    mix = np.fft.irfft(np.fft.rfft(mix, axis=1) * (1 + 1.3 * f ** 2 / (f ** 2 + 1100.0 ** 2)), mix.shape[1], axis=1) + low * 0.62
    mix = mix / np.percentile(np.abs(mix), 99.5)
    mix = np.tanh(mix * push) / np.tanh(push) * 0.85
    return mix * np.clip((T * SR - np.arange(mix.shape[1])) / (1.2 * SR), 0, 1)


STYLES = {"phonk": phonk, "house": house}


def make(style, parts, bpm):
    return STYLES[style](parts, bpm)


def whoosh(length=0.55):
    """Something passing by quickly, from left to right."""
    n = int(length * SR)
    u = np.linspace(0, 1, n)
    e = np.exp(-((u - 0.55) / 0.2) ** 2) * np.minimum((1 - u) / 0.1, 1)
    y = fm.noise(n, 250, 1400) * e + fm.noise(n, 1400, 6000) * e ** 2 * 0.6
    return np.stack([y * np.sqrt(1 - u), y * np.sqrt(u)]) * 1.2


def click():
    t = secs(0.06)
    y = np.sin(2 * np.pi * 1900 * t) * np.exp(-t / 0.006) + np.sin(2 * np.pi * 620 * t) * np.exp(-t / 0.012) * 0.7
    return np.stack([y, y]) * 0.5


if __name__ == "__main__":
    style, bpm, out, plan = sys.argv[1:5]
    x = make(style, [(int(p.split()[0]), p.split()[1]) for p in plan.split(",")], float(bpm))
    fm.save(out, x)
    print(f"{out}: {x.shape[1] / SR:.1f} s")
