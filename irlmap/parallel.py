"""All CPU cores for the heavy, independent per-tile work of a build (texture compression,
terrain grids, paving masks ...). Python runs one core per process, so this uses a pool of worker
processes; the functions passed in must be module-level (picklable) and their arguments plain data.

If the pool cannot be used (a worker crash, something that does not pickle), the work runs in this
process instead: slower, never wrong."""

from __future__ import annotations

import functools
import itertools
import multiprocessing
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import shared_memory

WORKERS = max(1, (os.cpu_count() or 2) - 2)     # two cores stay free for the launcher / the system
# Build speed: "gentle" (default) uses half the logical cores. A PC switched itself off twice under
# full all-core load during a build (Kernel-Power 41, no bugcheck, 2026-12-13/14); "full" = WORKERS.
MODE = os.environ.get("IRLMAP_BUILD_SPEED", "gentle")


def set_mode(mode: str):
    """Build speed for the next pool: "gentle" or "full" (an existing pool is shut down)."""
    global MODE
    mode = "full" if mode == "full" else "gentle"
    if mode != MODE:
        MODE = mode
        shutdown()


def cap() -> int:
    return WORKERS if MODE == "full" else max(1, min(WORKERS, (os.cpu_count() or 2) // 2))
WORKER_RAM = 1.6e9      # bytes a worker holds at most (measured: 15 workers ~20 GB in a 15 km road build)
RAM_RESERVE = 6e9       # left free for Windows and the other programs
_pool: ProcessPoolExecutor | None = None
_shared = None
_gen = itertools.count(1)
_cache: tuple = (0, None)       # (generation, shared state) in a worker


# A build and the game never work at the same time: together they load the processor and the graphics card
# fully, and a PC switched itself off while driving (Kernel-Power 41, 2026-12-24: a track was being built).
GAME = "acs.exe"
GAME_POLL = 2.0         # s between two looks at the process list
_seen = [0.0, False]


def game_running() -> bool:
    if os.environ.get("IRLMAP_IGNORE_GAME"):
        return False
    now = time.monotonic()
    if now - _seen[0] > GAME_POLL or not _seen[0]:
        try:
            import psutil
            on = any((p.info["name"] or "").lower() == GAME for p in psutil.process_iter(["name"]))
        except Exception:
            on = False
        _seen[:] = [now, on]
    return _seen[1]


def wait_for_game(stop=lambda: False):
    """Returns at once, or when the game has ended (or stop() says so)."""
    while game_running() and not stop():
        parent = multiprocessing.parent_process()
        if parent is not None and not parent.is_alive():
            os._exit(0)                     # the launcher was closed meanwhile
        time.sleep(0.5)


def _polite(fn, x):
    wait_for_game()
    return fn(x)


def workers() -> int:
    """Worker count for a new pool: by the cores, but only as many as the free memory carries."""
    try:
        import psutil
        free = psutil.virtual_memory().available
    except Exception:
        return cap()
    return int(max(1, min(cap(), (free - RAM_RESERVE) // WORKER_RAM)))


def lower_priority():
    """Run this process (and the workers it starts, which inherit it) below normal priority: a build
    must never make the PC unresponsive."""
    try:
        import psutil
        p = psutil.Process()
        p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    except Exception:
        pass


def _get_pool() -> ProcessPoolExecutor:
    global _pool
    if _pool is None:
        _pool = ProcessPoolExecutor(max_workers=workers(), initializer=lower_priority)
    return _pool


def pmap(fn, items, chunksize: int = 1) -> list:
    """[fn(x) for x in items] on all cores, in order."""
    items = list(items)
    fn = functools.partial(_polite, fn)
    if len(items) < 2 or WORKERS < 2:
        return [fn(x) for x in items]
    global _pool
    try:
        return list(_get_pool().map(fn, items, chunksize=chunksize))
    except Exception:                       # broken pool, pickling problem: do it here
        if _pool is not None:
            _pool.shutdown(wait=False, cancel_futures=True)
            _pool = None
        return [fn(x) for x in items]


def shutdown():
    """End the worker processes (after a build: they hold the last shared state in memory)."""
    global _pool
    if _pool is not None:
        _pool.shutdown(wait=False, cancel_futures=True)
        _pool = None


def _shared_of(gen, name, size):
    """The shared state of generation `gen`, read once per worker from shared memory."""
    global _cache
    if _cache[0] != gen:
        _cache = (0, None)                  # free the previous one first
        shm = shared_memory.SharedMemory(name=name)
        try:
            view = shm.buf[:size]
            data = pickle.loads(view)
            view.release()
        finally:
            shm.close()
        _cache = (gen, data)
    return _cache[1]


def _call(job):
    wait_for_game()
    gen, name, size, fn, x = job
    return fn(_shared_of(gen, name, size), x)


def by_cells(fn, shared, pts, cell: float = 64.0) -> list:
    """fn(shared, pts_subset) -> tuple of per-point arrays, run for spatially compact groups of the
    points (whole cells of `cell` metres) on all cores; returns the arrays for all points, in order."""
    import numpy as np
    pts = np.asarray(pts, float)
    if not len(pts):
        return fn(shared, pts)
    keys = np.floor(pts / cell).astype(np.int64)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.ravel()
    order = np.argsort(inv, kind="stable")
    n_jobs = max(1, min(len(pts) // 200, 6 * WORKERS))
    # equal-sized groups, each split moved forward to the next cell boundary (a cell stays whole)
    cuts = np.r_[np.flatnonzero(np.diff(inv[order])) + 1, len(order)]
    bounds = sorted({0, len(order)} | {int(cuts[min(np.searchsorted(cuts, len(order) * k // n_jobs), len(cuts) - 1)])
                                       for k in range(1, n_jobs)})
    groups = [order[a:b] for a, b in zip(bounds[:-1], bounds[1:])]
    res = pmap_shared(fn, shared, [pts[g] for g in groups])
    single = not isinstance(res[0], tuple)
    parts = [(r,) if single else r for r in res]
    out = []
    for k in range(len(parts[0])):
        first = parts[0][k]
        arr = np.empty((len(pts),) + first.shape[1:], first.dtype)
        for g, p in zip(groups, parts):
            arr[g] = p[k]
        out.append(arr)
    return out[0] if single else tuple(out)


def pmap_shared(fn, shared, items, progress=None, chunksize: int = 1) -> list:
    """[fn(shared, x) for x in items] on all cores, in order. `shared` (roads, height field ...) is
    pickled once into shared memory; each worker of the (kept) pool reads it once per call, not with
    every item. progress(done, total) as results come in."""
    global _pool
    items = list(items)
    out = []
    if len(items) >= 4 and WORKERS >= 2:
        shm = None
        try:
            blob = pickle.dumps(shared, protocol=pickle.HIGHEST_PROTOCOL)
            shm = shared_memory.SharedMemory(create=True, size=max(1, len(blob)))
            shm.buf[:len(blob)] = blob
            gen = next(_gen)
            jobs = [(gen, shm.name, len(blob), fn, x) for x in items]
            del blob
            for r in _get_pool().map(_call, jobs, chunksize=chunksize):
                out.append(r)
                if progress:
                    progress(len(out), len(items))
            return out
        except Exception as e:              # fall back to this process (logged by the caller's log)
            print(f"parallel: {type(e).__name__}: {e}; running on one core", flush=True)
            shutdown()
            out = []
        finally:
            if shm is not None:
                shm.close()
                shm.unlink()
    for x in items:
        wait_for_game()
        out.append(fn(shared, x))
        if progress:
            progress(len(out), len(items))
    return out
