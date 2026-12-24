"""Quiet test starts: Assetto Corsa minimised and without sound, so a test run never disturbs whoever works at the PC.

Only the test tools use this (`ac.QUIET = True`); the launcher's Drive button starts AC normally.
- audio.ini MASTER=0 and video.ini FULLSCREEN=0 (an exclusive full-screen window grabs the monitor), put back
  key by key when AC has ended. The old values also lie in cfg/irlmap_quiet.json: if a test is killed, the next
  start of AC through irlmap restores them (`restore`).
- a thread minimises every window of the process as soon as it appears, without activating anything, and gives the
  focus back to the window that had it."""

from __future__ import annotations

import atexit
import ctypes
import json
import re
import threading
import time
from ctypes import wintypes

KEYS = (("audio.ini", "LEVELS", "MASTER", "0.0"), ("video.ini", "VIDEO", "FULLSCREEN", "0"))
STATE = "irlmap_quiet.json"
SW_SHOWMINNOACTIVE = 7


def _pat(section, key):
    return rf"(?ms)(^\[{section}\][^\[]*?^{key}=)([^\r\n]*)"


def _swap(path, section, key, value):
    """Set one value in place; returns the old one (None: no such key, nothing written)."""
    from . import ac
    if not path.exists():
        return None
    text = path.read_bytes().decode("utf-8", errors="surrogateescape")
    m = re.search(_pat(section, key), text)
    if m is None:
        return None
    if m.group(2) != value:
        ac.safe_write(path, (text[:m.start(2)] + value + text[m.end(2):]).encode("utf-8", errors="surrogateescape"))
    return m.group(2)


def apply(cfg) -> None:
    restore(cfg)
    from . import ac
    old = []
    for name, section, key, _ in KEYS:
        path = cfg / name
        m = re.search(_pat(section, key), path.read_bytes().decode("utf-8", errors="ignore")) if path.exists() else None
        if m:
            old.append([name, section, key, m.group(2)])
    ac.safe_write(cfg / STATE, json.dumps(old))       # first the note, then the change
    for name, section, key, value in KEYS:
        _swap(cfg / name, section, key, value)


def restore(cfg) -> None:
    f = cfg / STATE
    if not f.exists():
        return
    try:
        old = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        old = []
    for name, section, key, value in old:
        _swap(cfg / name, section, key, value)
    f.unlink(missing_ok=True)


def _windows(pid):
    u = ctypes.windll.user32
    found = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def each(h, _):
        p = wintypes.DWORD()
        u.GetWindowThreadProcessId(wintypes.HWND(h), ctypes.byref(p))
        if p.value == pid and u.IsWindowVisible(wintypes.HWND(h)):
            found.append(h)
        return True

    u.EnumWindows(each, 0)
    return found


def _give_back(front, holder):
    """Activate `front` again. Windows lets only the thread that owns the foreground do that, so join its
    input queue for the call."""
    u = ctypes.windll.user32
    if not u.IsWindow(wintypes.HWND(front)):
        return
    me = ctypes.windll.kernel32.GetCurrentThreadId()
    other = u.GetWindowThreadProcessId(wintypes.HWND(holder), None)
    joined = u.AttachThreadInput(me, other, True)
    try:
        u.SetForegroundWindow(wintypes.HWND(front))
    finally:
        if joined:
            u.AttachThreadInput(me, other, False)


def watch(proc, cfg) -> threading.Thread:
    """Keep the windows of proc minimised until it ends, then restore the settings."""
    u = ctypes.windll.user32
    u.GetForegroundWindow.restype = wintypes.HWND

    def run():
        front = u.GetForegroundWindow()
        t0 = time.time()
        while proc.poll() is None:
            mine = _windows(proc.pid)
            fg = u.GetForegroundWindow()
            if fg and fg not in mine:
                front = fg
            for h in mine:
                if not u.IsIconic(wintypes.HWND(h)):
                    u.ShowWindowAsync(wintypes.HWND(h), SW_SHOWMINNOACTIVE)
            if fg in mine and front:      # a minimised window can still own the keyboard
                _give_back(front, fg)
            time.sleep(0.02 if time.time() - t0 < 60 else 0.2)
        restore(cfg)

    atexit.register(restore, cfg)
    th = threading.Thread(target=run, daemon=True)
    th.start()
    return th


def startup_info():
    import subprocess
    si = subprocess.STARTUPINFO()
    si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    si.wShowWindow = SW_SHOWMINNOACTIVE
    return si
