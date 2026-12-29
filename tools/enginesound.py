"""The sound of a car's engine for a film, from the car's own sound bank of the installed game, silent and without starting
it (FMOD writes straight into a file):

    py tools/enginesound.py <car> <engine_ext|engine_int> <curve.txt> <out.wav>

curve.txt: one line "rpm gas" per 1024 samples at 48 kHz (21.3 ms). The banks need one filter that lives in acs.exe
("FMOD Distance Filter"); here a filter of that name lets the sound through as it is."""

import ctypes as C
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from irlmap import ac  # noqa: E402

P = C.c_void_p


class _Float(C.Structure):
    _fields_ = [("lo", C.c_float), ("hi", C.c_float), ("std", C.c_float), ("map", C.c_int), ("n", C.c_int), ("a", P), ("b", P)]


class _Any(C.Union):
    _fields_ = [("f", _Float), ("d", C.c_int)]


class _Par(C.Structure):
    _fields_ = [("type", C.c_int), ("name", C.c_char * 16), ("label", C.c_char * 16), ("desc", C.c_char_p), ("u", _Any)]


class _Dsp(C.Structure):
    _fields_ = ([("sdk", C.c_uint), ("name", C.c_char * 32), ("ver", C.c_uint), ("ins", C.c_int), ("outs", C.c_int)]
                + [(f"c{q}", P) for q in range(6)] + [("n", C.c_int), ("p", C.POINTER(C.POINTER(_Par)))] + [(f"d{q}", P) for q in range(13)])


def check(result, what):
    if result:
        raise SystemExit(f"FMOD error {result}: {what}")


def main(car, event, curve, out):
    root = ac.ac_root()
    os.add_dll_directory(str(root))
    low_lib, lib = C.WinDLL(str(root / "fmod64.dll")), C.WinDLL(str(root / "fmodstudio64.dll"))
    s, low = P(), P()
    check(lib.FMOD_Studio_System_Create(C.byref(s), 0x10800), "create")
    lib.FMOD_Studio_System_GetLowLevelSystem(s, C.byref(low))
    check(low_lib.FMOD_System_SetOutput(low, 5), "output")                       # a wav file, as fast as it goes
    check(low_lib.FMOD_System_SetSoftwareFormat(low, 48000, 3, 0), "format")
    check(lib.FMOD_Studio_System_Initialize(s, 256, 4, 3, C.c_char_p(str(out).encode())), "init")

    def par(name, a, b, c):
        q = _Par(0, name, b"", b"")
        q.u.f = _Float(a, b, c, 0, 0, None, None)
        return q
    pars = [par(b"Max Dist", 0, 10000, 20), par(b"Frequency", 10, 22000, 1500), _Par(3, b"3D Attributes", b"", b"")]
    pars[2].u.d = -2
    dsp = _Dsp(108, b"FMOD Distance Filter", 0x10000, 1, 1)
    dsp.n, dsp.p = 3, (C.POINTER(_Par) * 3)(*[C.pointer(q) for q in pars])
    f1, f2 = C.CFUNCTYPE(C.c_int, P, C.c_int, C.c_float)(lambda *a: 0), C.CFUNCTYPE(C.c_int, P, C.c_int, P, C.c_uint)(lambda *a: 0)
    dsp.d0, dsp.d3 = C.cast(f1, P), C.cast(f2, P)
    check(lib.FMOD_Studio_System_RegisterPlugin(s, C.byref(dsp)), "filter")
    folder = root / "content/cars" / car / "sfx"
    for bank in (root / "content/sfx/common.strings.bank", root / "content/sfx/common.bank", folder / f"{car}.bank"):
        check(lib.FMOD_Studio_System_LoadBankFile(s, str(bank).encode(), 0, C.byref(P())), bank.name)
    ids = {}
    for g in (root / "content/sfx/GUIDs.txt", folder / "GUIDs.txt"):
        if g.exists():
            ids.update((b, a) for a, b in re.findall(r"(\{[^}]+\}) (event:\S+)", g.read_text(errors="ignore")))
    guid, desc, inst, state = (C.c_ubyte * 16)(), P(), P(), C.c_int(-1)
    check(lib.FMOD_Studio_ParseID(ids[f"event:/cars/{car}/{event}"].encode(), guid), "id")
    check(lib.FMOD_Studio_System_GetEventByID(s, guid, C.byref(desc)), "event")
    lib.FMOD_Studio_EventDescription_LoadSampleData(desc)
    skipped = 0
    while state.value != 3 and skipped < 800:                                       # (every update writes 1024 samples)
        lib.FMOD_Studio_System_Update(s)
        lib.FMOD_Studio_EventDescription_GetSampleLoadingState(desc, C.byref(state))
        skipped += 1
        time.sleep(0.01)
    check(lib.FMOD_Studio_EventDescription_CreateInstance(desc, C.byref(inst)), "instance")
    lib.FMOD_Studio_EventInstance_Set3DAttributes(inst, (C.c_float * 12)(0, 0, 2, 0, 0, 0, 0, 0, 1, 0, 1, 0))
    lib.FMOD_Studio_System_SetListenerAttributes(s, 0, (C.c_float * 12)(0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0))
    points = [[float(v) for v in line.split()] for line in Path(curve).read_text().splitlines() if line.strip()]
    warm = 12
    for k in range(-warm, len(points)):
        rpm, gas = points[max(k, 0)]
        lib.FMOD_Studio_EventInstance_SetParameterValue(inst, b"rpms", C.c_float(rpm))
        lib.FMOD_Studio_EventInstance_SetParameterValue(inst, b"throttle", C.c_float(gas))
        if k == -warm:
            check(lib.FMOD_Studio_EventInstance_Start(inst), "start")
        lib.FMOD_Studio_System_Update(s)
    lib.FMOD_Studio_System_Release(s)
    print(f"skip {(skipped + warm) * 1024}")            # samples before the curve starts


if __name__ == "__main__":
    main(*sys.argv[1:])
