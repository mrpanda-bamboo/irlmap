"""Logs: the launcher's own log (rotating file), one file per build, and the logs of Assetto Corsa
and Custom Shaders Patch, for the Logs page of the launcher."""

from __future__ import annotations

import logging
import logging.handlers
import re
import sys
import time
from pathlib import Path

from . import DATA_ROOT, ac

LOG_DIR = DATA_ROOT / "logs"
BUILD_DIR = LOG_DIR / "builds"
log = logging.getLogger("irlmap")


class _Tee:
    """Copy of stdout/stderr into the launcher log (the windowed exe has no console)."""

    def __init__(self, stream, level):
        self.stream, self.level, self.buf = stream, level, ""

    def write(self, s):
        if self.stream is not None:
            try:
                self.stream.write(s)
            except Exception:
                pass
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            if line.strip():
                log.log(self.level, line.rstrip())
        return len(s)

    def flush(self):
        if self.stream is not None:
            try:
                self.stream.flush()
            except Exception:
                pass


def setup():
    """Launcher log in logs/launcher.log (1 MB x 3), stdout/stderr and uncaught errors included."""
    if log.handlers:
        return
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    h = logging.handlers.RotatingFileHandler(LOG_DIR / "launcher.log", maxBytes=1_000_000, backupCount=3,
                                             encoding="utf-8")
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%Y-%m-%d %H:%M:%S"))
    log.addHandler(h)
    log.setLevel(logging.INFO)
    log.propagate = False
    sys.stdout = _Tee(sys.stdout, logging.INFO)
    sys.stderr = _Tee(sys.stderr, logging.ERROR)
    sys.excepthook = lambda t, v, tb: log.error("Uncaught error", exc_info=(t, v, tb))
    logging.getLogger("werkzeug").setLevel(logging.WARNING)   # no line per HTTP request


def build_file(job_id: str, title: str) -> Path:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", title).strip("_")[:40] or "track"
    return BUILD_DIR / f"{time.strftime('%Y-%m-%d_%H-%M-%S')}_{safe}_{job_id}.log"


def _ac_logs() -> dict:
    docs = ac.documents() / "Assetto Corsa" / "logs"
    return {"ac": ("Assetto Corsa", docs / "log.txt"), "csp": ("Custom Shaders Patch", docs / "custom_shaders_patch.log")}


def sources() -> list[dict]:
    out = [{"id": "launcher", "name": "Launcher", "path": str(LOG_DIR / "launcher.log")}]
    for k, (name, p) in _ac_logs().items():
        out.append({"id": k, "name": name, "path": str(p)})
    builds = sorted(BUILD_DIR.glob("*.log"), key=lambda p: -p.stat().st_mtime) if BUILD_DIR.exists() else []
    for p in builds[:40]:
        stamp, _, rest = p.stem.partition("_")
        tm, _, rest = rest.partition("_")
        title = rest.rsplit("_", 1)[0].replace("_", " ")
        out.append({"id": "build:" + p.name, "name": title or "Build", "when": f"{stamp} {tm.replace('-', ':')}",
                    "path": str(p), "build": True, "size": p.stat().st_size})
    for s in out:
        p = Path(s["path"])
        s["exists"] = p.exists()
        s["mtime"] = p.stat().st_mtime if p.exists() else 0
    return out


ERR = re.compile(r"error|exception|traceback|failed|fatal|cannot|can't|unable", re.I)
WARN = re.compile(r"warn|missing|not found|ignored|invalid", re.I)


def read(source: str, lines: int = 800, level: str = "all", q: str = "") -> dict:
    if source.startswith("build:"):
        name = Path(source[6:]).name
        p = BUILD_DIR / name
    elif source == "launcher":
        p = LOG_DIR / "launcher.log"
    elif source in _ac_logs():
        p = _ac_logs()[source][1]
    else:
        raise KeyError(source)
    if not p.exists():
        return {"path": str(p), "lines": [], "total": 0}
    with open(p, "rb") as f:   # tail only: AC logs get large
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - 4_000_000))
        text = f.read().decode("utf-8", errors="ignore")
    rows = text.splitlines()
    out = []
    for i, line in enumerate(rows):
        lv = "error" if ERR.search(line) else ("warn" if WARN.search(line) else "info")
        if level == "errors" and lv != "error":
            continue
        if level == "warnings" and lv == "info":
            continue
        if q and q.lower() not in line.lower():
            continue
        out.append({"n": i + 1, "t": line, "lv": lv})
    return {"path": str(p), "lines": out[-lines:], "total": len(rows), "matched": len(out)}
