"""Rust kernels (native/ -> irlmap/irlmap_native.dll, see build-native.bat), called through ctypes.

Optional: without the DLL (or with IRLMAP_NO_NATIVE=1) every caller keeps its numpy code.
`lib` is None then."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np

ABI = 3
_P = ctypes.c_void_p
_N = ctypes.c_size_t
_F = ctypes.c_double


def _load():
    if os.environ.get("IRLMAP_NO_NATIVE"):
        return None
    path = Path(__file__).with_name("irlmap_native.dll")
    try:
        dll = ctypes.CDLL(str(path))
        if dll.irlmap_abi() != ABI:
            return None
    except (OSError, AttributeError):
        return None
    dll.irlmap_bc1.argtypes = [_P, _N, _N, _P, _N]
    dll.irlmap_bc1.restype = None
    dll.irlmap_project.argtypes = [_P, _N, _F, _F, _F, _F, _F, _P, _P, _P]
    dll.irlmap_project.restype = None
    dll.irlmap_project_many.argtypes = [_P, _N, _P, _P, _P, _N, _P, _P, _P]
    dll.irlmap_project_many.restype = None
    dll.irlmap_bvh_new.argtypes, dll.irlmap_bvh_new.restype = [_P, _P, _N, _N], _P
    dll.irlmap_bvh_free.argtypes, dll.irlmap_bvh_free.restype = [_P], None
    dll.irlmap_bvh_trace.argtypes = [_P, _P, _P, _P, _N, ctypes.c_uint8, ctypes.c_uint8, _P, _P, _P, _N]
    dll.irlmap_bvh_trace.restype = None
    return dll


lib = _load()


class Bvh:
    """Ray casting against triangles (n, 3, 3) on all cores (native/src/trace.rs). flags: a byte per
    triangle; cast(want=mask) only sees triangles sharing a bit with the mask."""

    def __init__(self, tris, flags=None):
        t = np.ascontiguousarray(tris, np.float32).reshape(-1, 9)
        f = np.ones(len(t), np.uint8) if flags is None else np.ascontiguousarray(flags, np.uint8)
        assert len(t) == len(f)
        self._b = lib.irlmap_bvh_new(t.ctypes.data, f.ctypes.data, len(t), 0)

    def __del__(self):
        if getattr(self, "_b", None):
            lib.irlmap_bvh_free(self._b)
            self._b = None

    def cast(self, org, dirs, tmax=1e9, want=255, any_hit=False):
        """-> (distance in units of dir, triangle or -1, barycentrics) per ray."""
        o = np.ascontiguousarray(org, np.float32).reshape(-1, 3)
        n = len(o)
        d = np.ascontiguousarray(np.broadcast_to(np.asarray(dirs, np.float32), (n, 3)))
        m = np.ascontiguousarray(np.broadcast_to(np.asarray(tmax, np.float32), (n,)))
        t, i, uv = np.empty(n, np.float32), np.empty(n, np.int32), np.empty((n, 2), np.float32)
        lib.irlmap_bvh_trace(self._b, o.ctypes.data, d.ctypes.data, m.ctypes.data, n, want, int(any_hit),
                             t.ctypes.data, i.ctypes.data, uv.ctypes.data, 0)
        return t, i, uv


def bc1(rgb: np.ndarray) -> bytes:
    """dds.bc1_blocks: (H, W, 3) uint8 -> BC1 blocks."""
    rgb = np.ascontiguousarray(rgb, np.uint8)
    h, w, _ = rgb.shape
    out = np.empty((h // 4) * (w // 4) * 8, np.uint8)
    lib.irlmap_bc1(rgb.ctypes.data, h, w, out.ctypes.data, 0)
    return out.tobytes()


def project(p, a, b):
    """roads._project: points p (..., 2) on the segment a -> b."""
    p = np.asarray(p, np.float64)
    shape = p.shape[:-1]
    q = np.ascontiguousarray(p.reshape(-1, 2))
    n = len(q)
    d = b - a
    dd = float(d @ d) or 1e-12               # (as roads._project, BLAS dot included)
    t, dist, off = np.empty(n), np.empty(n), np.empty(n)
    lib.irlmap_project(q.ctypes.data, n, float(a[0]), float(a[1]), float(b[0]), float(b[1]), dd,
                       t.ctypes.data, dist.ctypes.data, off.ctypes.data)
    return t.reshape(shape), dist.reshape(shape), off.reshape(shape)


def project_many(p, a, b):
    """roads._project_many: points p (n, 2) on segments a -> b ((S, 2)): t, dist, off (n, S)."""
    p = np.ascontiguousarray(p, np.float64)
    a = np.ascontiguousarray(a, np.float64)
    b = np.ascontiguousarray(b, np.float64)
    n, s = len(p), len(a)
    d = b - a
    dd = (d * d).sum(axis=1)
    dd = np.ascontiguousarray(np.where(dd == 0, 1e-12, dd))
    t, dist, off = np.empty((n, s)), np.empty((n, s)), np.empty((n, s))
    lib.irlmap_project_many(p.ctypes.data, n, a.ctypes.data, b.ctypes.data, dd.ctypes.data, s,
                            t.ctypes.data, dist.ctypes.data, off.ctypes.data)
    return t, dist, off
