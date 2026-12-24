"""Build progress and time left.

The pipeline reports (stage, fraction within the stage, label). Stages differ a lot in length and
some report nothing for minutes, so a fixed weight per stage made the bar hang and jump, and the
time left (elapsed * (1 - p) / p) grew while the bar stood still.

Here every stage has an expected duration: learnt from earlier builds on this computer
(build_times.json, seconds per stage per tile), otherwise a default. The overall fraction is
expected time done / expected total; inside a stage that reports nothing the fraction creeps
along with the time spent (never past 95 % of the stage). The time left is the expected rest,
corrected by how fast this build has been so far.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

# default seconds per stage for a 30-tile build (a ~6 km road with 250 m corridor)
DEFAULT_S = {"route": 8, "dem": 45, "osm": 40, "roads": 35, "ortho": 120, "terrain": 70,
             "objects": 60, "export": 260}
ORDER = list(DEFAULT_S)
REF_TILES = 30
FIXED = {"route", "osm"}        # do not grow with the size of the region
HISTORY = 12                    # builds kept per stage


class _NoControl:
    paused = False

    def check(self):
        pass


def _load(path: Path | None) -> dict:
    if not path:
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


class Progress:
    """Callable progress sink of one build: prog(stage, frac, label). snapshot() gives the overall
    fraction and the seconds left at any moment, also between two reports."""

    def __init__(self, cb=None, control=None, history: Path | None = None, clock=time.monotonic):
        self.cb = cb or (lambda frac, label: None)
        self.control = control or _NoControl()
        self.history = history
        self.clock = clock
        self.tiles = REF_TILES
        self.learnt = _load(history)              # {stage: [seconds per tile, ...]}
        self.start = clock()
        self.paused_s = 0.0
        self._pause_t = None
        self.stage, self.frac, self.label = ORDER[0], 0.0, "Preparing"
        self.stage_t0 = self.start
        self.done_s = {}                           # actual seconds of finished stages
        self.best = 0.0                            # the fraction shown never goes back

    # -- expected durations ----------------------------------------------------------------
    def set_size(self, tiles: int):
        self.tiles = max(1, int(tiles))

    def expected(self, stage: str) -> float:
        per = self.learnt.get(stage)
        if per:
            per = sorted(per)[len(per) // 2]       # median: one odd build does not spoil it
            return max(1.0, per * (1 if stage in FIXED else self.tiles))
        base = DEFAULT_S[stage]
        return base if stage in FIXED else base * self.tiles / REF_TILES

    # -- reports from the pipeline ---------------------------------------------------------
    def _now(self) -> float:
        """Seconds of build time (pauses do not count)."""
        t = self.clock()
        if self._pause_t is not None:
            t = self._pause_t
        return t - self.paused_s

    def _paused_watch(self):
        if self.control.paused and self._pause_t is None:
            self._pause_t = self.clock()
        elif not self.control.paused and self._pause_t is not None:
            self.paused_s += self.clock() - self._pause_t
            self._pause_t = None

    def __call__(self, stage, frac, label):
        self._paused_watch()
        self.control.check()
        self._paused_watch()
        if stage != self.stage and ORDER.index(stage) > ORDER.index(self.stage):
            now = self._now()
            self.done_s[self.stage] = now - self.stage_t0
            for skipped in ORDER[ORDER.index(self.stage) + 1:ORDER.index(stage)]:
                self.done_s[skipped] = 0.0
            self.stage, self.frac, self.stage_t0 = stage, 0.0, now
        if stage == self.stage:
            self.frac = max(self.frac, min(max(float(frac), 0.0), 1.0))
        self.label = label
        f, _ = self.snapshot()
        self.cb(f, label)

    # -- what the launcher shows -----------------------------------------------------------
    def _pace(self) -> float:
        """How much slower (> 1) or faster than expected this build has been so far."""
        exp = sum(self.expected(s) for s in self.done_s if self.done_s[s] > 0)
        act = sum(v for v in self.done_s.values())
        if exp < 20:
            return 1.0
        return min(max(act / exp, 0.4), 3.0)

    def snapshot(self) -> tuple[float, float]:
        """(overall fraction 0..1, seconds left)."""
        self._paused_watch()
        pace = self._pace()
        exp = {s: self.expected(s) for s in ORDER}
        total = sum(exp.values())
        i = ORDER.index(self.stage)
        done = sum(exp[s] for s in ORDER[:i])
        e = exp[self.stage] * pace
        spent = self._now() - self.stage_t0
        creep = 0.95 * (1 - math.exp(-spent / max(e, 1.0)))   # moves even when the stage says nothing
        f_stage = max(self.frac, min(creep, 0.95))
        if self.frac >= 0.15 and spent > 5:                       # the stage reports itself: trust its rate
            left_stage = spent * (1 - self.frac) / self.frac
            left_stage = 0.5 * left_stage + 0.5 * max(e - spent, 0.0) if self.frac < 0.4 else left_stage
        else:
            left_stage = max(e - spent, 0.08 * e)
        left = left_stage + pace * sum(exp[s] for s in ORDER[i + 1:])
        frac = (done + exp[self.stage] * f_stage) / total
        self.best = max(self.best, min(frac, 0.995))
        return self.best, max(left, 0.0)

    def finish(self):
        """Learn from this build (called once it ended without error)."""
        if not self.history:
            return
        self.done_s[self.stage] = self._now() - self.stage_t0
        data = _load(self.history)
        for s, sec in self.done_s.items():
            if sec <= 0:
                continue
            per = sec if s in FIXED else sec / self.tiles
            data[s] = (data.get(s, []) + [round(per, 3)])[-HISTORY:]
        try:
            self.history.write_text(json.dumps(data), encoding="utf-8")
        except OSError:
            pass
