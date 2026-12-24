"""Build progress: smooth fraction and a time left that counts down instead of growing."""
from irlmap import eta


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_fraction_moves_while_a_stage_is_silent():
    c = Clock()
    p = eta.Progress(clock=c)
    p.set_size(30)
    p("objects", 0.0, "Buildings")
    f0, left0 = p.snapshot()
    c.t += 30
    f1, left1 = p.snapshot()
    assert f1 > f0 and left1 < left0          # no hanging bar, the time left goes down


def test_time_left_counts_down_with_steady_reports():
    c = Clock()
    p = eta.Progress(clock=c)
    lefts = []
    for i in range(1, 9):
        c.t += 15
        p("ortho", i / 10, "Aerial imagery")
        lefts.append(p.snapshot()[1])
    assert all(b <= a + 1 for a, b in zip(lefts, lefts[1:]))


def test_fraction_never_goes_back_and_learns(tmp_path):
    c = Clock()
    hist = tmp_path / "times.json"
    p = eta.Progress(clock=c, history=hist)
    p.set_size(10)
    seen = []
    for stage in eta.ORDER:
        for f in (0.0, 0.5, 1.0):
            c.t += 4
            p(stage, f, stage)
            seen.append(p.snapshot()[0])
    assert seen == sorted(seen)
    p.finish()
    q = eta.Progress(clock=c, history=hist)
    q.set_size(10)
    assert abs(q.expected("export") - 8) < 0.5     # 2 reports of 4 s each (+ the start) -> about 8 s learnt
