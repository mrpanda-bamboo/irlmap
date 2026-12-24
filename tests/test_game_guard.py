"""A build stands still while Assetto Corsa runs (both together switched a PC off)."""
import threading
import time

from irlmap import parallel, pipeline


def _double(x):
    return 2 * x


def test_build_waits_for_the_game(monkeypatch):
    on = [True]
    monkeypatch.setattr(parallel, "game_running", lambda: on[0])
    c, done = pipeline.Control(), []
    t = threading.Thread(target=lambda: (c.check(), done.append(1)), daemon=True)
    t.start()
    time.sleep(0.8)
    assert not done
    on[0] = False
    t.join(3)
    assert done


def test_cancel_works_while_the_game_runs(monkeypatch):
    monkeypatch.setattr(parallel, "game_running", lambda: True)
    c = pipeline.Control()
    c.cancel()
    try:
        c.check()
        assert False
    except pipeline.Cancelled:
        pass


def test_pool_still_works():
    assert parallel.pmap(_double, range(5)) == [0, 2, 4, 6, 8]
