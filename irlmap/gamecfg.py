"""Assetto Corsa's own settings (sound, graphics, camera, assists, wheel, VR), read and written in
place in Documents/Assetto Corsa/cfg so the launcher can change them without the AC launcher.

Edits keep the file as it is (comments, order, unknown keys) and only replace the one value. While
irlmap's keyboard mode is on, controls.ini and assists.ini are generated from their
*.irlmap-backup copies, so a change is written to the backup too and survives switching back."""

from __future__ import annotations

import re
from pathlib import Path

from . import ac

# (group, id, file, section, key, kind, label, extra)
#   kind: "pct" 0..1 shown as %, "range" (min, max, step, unit), "switch" 0/1, "select" [(value, label)]
FPS = [("0", "Unlimited"), ("16.67", "60 fps"), ("11.11", "90 fps"), ("8.33", "120 fps"), ("6.94", "144 fps"),
       ("6.06", "165 fps"), ("4.17", "240 fps")]
LEVEL = [("0", "Off"), ("1", "Low"), ("2", "Medium"), ("3", "High"), ("4", "Very high"), ("5", "Ultra")]
AID = [("0", "Off"), ("1", "Factory"), ("2", "On")]

SCHEMA = [
    # sound
    ("audio", "master", "audio.ini", "LEVELS", "MASTER", "pct", "Master volume", None),
    ("audio", "engine", "audio.ini", "LEVELS", "ENGINE", "pct", "Engine", None),
    ("audio", "tyres", "audio.ini", "LEVELS", "TYRES", "pct", "Tyres", None),
    ("audio", "surfaces", "audio.ini", "LEVELS", "SURFACES", "pct", "Road surface", None),
    ("audio", "wind", "audio.ini", "LEVELS", "WIND", "pct", "Wind", None),
    ("audio", "dirt", "audio.ini", "LEVELS", "DIRT_BOTTOM", "pct", "Gravel under the car", None),
    ("audio", "opponents", "audio.ini", "LEVELS", "OPPONENTS", "pct", "Other cars", None),
    ("audio", "ui", "audio.ini", "LEVELS", "UISOUNDS", "pct", "Menu sounds", None),
    ("audio", "music", "audio.ini", "LEVELS", "MUSIC", "pct", "Music", None),
    # graphics
    ("graphics", "fps", "video.ini", "VIDEO", "FPS_CAP_MS", "select", "Frame rate limit", FPS),
    ("graphics", "vsync", "video.ini", "VIDEO", "VSYNC", "switch", "Vertical sync", None),
    ("graphics", "fullscreen", "video.ini", "VIDEO", "FULLSCREEN", "switch", "Full screen", None),
    ("graphics", "aa", "video.ini", "VIDEO", "AASAMPLES", "select", "Anti-aliasing",
     [("1", "Off"), ("2", "2×"), ("4", "4×"), ("8", "8×")]),
    ("graphics", "aniso", "video.ini", "VIDEO", "ANISOTROPIC", "select", "Texture filtering",
     [("1", "Off"), ("2", "2×"), ("4", "4×"), ("8", "8×"), ("16", "16×")]),
    ("graphics", "shadows", "video.ini", "VIDEO", "SHADOW_MAP_SIZE", "select", "Shadow resolution",
     [("1024", "1024"), ("2048", "2048"), ("4096", "4096")]),
    ("graphics", "world", "video.ini", "ASSETTOCORSA", "WORLD_DETAIL", "select", "World detail", LEVEL),
    ("graphics", "smoke", "video.ini", "EFFECTS", "SMOKE", "select", "Tyre smoke", LEVEL),
    ("graphics", "blur", "video.ini", "EFFECTS", "MOTION_BLUR", "select", "Motion blur", LEVEL),
    ("graphics", "pp", "video.ini", "POST_PROCESS", "ENABLED", "switch", "Post-processing", None),
    ("graphics", "ppq", "video.ini", "POST_PROCESS", "QUALITY", "select", "Post-processing quality", LEVEL),
    ("graphics", "glare", "video.ini", "POST_PROCESS", "GLARE", "select", "Glare", LEVEL),
    ("graphics", "dof", "video.ini", "POST_PROCESS", "DOF", "select", "Depth of field", LEVEL),
    ("graphics", "rays", "video.ini", "POST_PROCESS", "RAYS_OF_GOD", "switch", "Sun rays", None),
    ("graphics", "heat", "video.ini", "POST_PROCESS", "HEAT_SHIMMER", "switch", "Heat shimmer", None),
    ("graphics", "mirror_hq", "video.ini", "MIRROR", "HQ", "switch", "High quality mirrors", None),
    ("graphics", "saturation", "video.ini", "SATURATION", "LEVEL", "range", "Colour saturation", (0, 200, 5, "%")),
    # camera
    ("camera", "fov", "camera_onboard.ini", "MODE", "FOV", "range", "Cockpit field of view", (30, 100, 1, "°")),
    ("camera", "hide_arms", "video.ini", "ASSETTOCORSA", "HIDE_ARMS", "switch", "Hide driver's arms", None),
    ("camera", "hide_wheel", "video.ini", "ASSETTOCORSA", "HIDE_STEER", "switch", "Hide steering wheel", None),
    ("camera", "head_turn", "camera_onboard.ini", "ROTATION", "HEAD_MAX_DEGREES", "range",
     "Look into corners", (0, 90, 5, "°")),
    # assists
    ("assists", "abs", "assists.ini", "ASSISTS", "ABS", "select", "ABS", AID),
    ("assists", "tc", "assists.ini", "ASSISTS", "TRACTION_CONTROL", "select", "Traction control", AID),
    ("assists", "esp", "assists.ini", "ASSISTS", "STABILITY_CONTROL", "range", "Stability control", (0, 100, 5, "%")),
    ("assists", "autoshift", "assists.ini", "ASSISTS", "AUTO_SHIFTER", "switch", "Automatic gears", None),
    ("assists", "autoclutch", "assists.ini", "ASSISTS", "AUTO_CLUTCH", "switch", "Automatic clutch", None),
    ("assists", "autoblip", "assists.ini", "ASSISTS", "AUTO_BLIP", "switch", "Throttle blip on downshift", None),
    ("assists", "line", "assists.ini", "ASSISTS", "IDEAL_LINE", "switch", "Ideal line", None),
    ("assists", "damage", "assists.ini", "ASSISTS", "DAMAGE", "range", "Mechanical damage", (0, 100, 10, "%")),
    ("assists", "vdamage", "assists.ini", "ASSISTS", "VISUALDAMAGE", "switch", "Visual damage", None),
    ("assists", "wear", "assists.ini", "ASSISTS", "TYRE_WEAR", "switch", "Tyre wear", None),
    ("assists", "fuel", "assists.ini", "ASSISTS", "FUEL_RATE", "switch", "Fuel use", None),
    ("assists", "blankets", "assists.ini", "ASSISTS", "TYRE_BLANKETS", "switch", "Warm tyres at the start", None),
    # wheel
    ("wheel", "ffb", "controls.ini", "STEER", "FF_GAIN", "range", "Force feedback strength", (0, 2, 0.05, "×")),
    ("wheel", "ffb_filter", "controls.ini", "STEER", "FILTER_FF", "pct", "Force feedback smoothing", None),
    ("wheel", "min_ff", "controls.ini", "FF_TWEAKS", "MIN_FF", "range", "Minimum force", (0, 0.2, 0.01, "")),
    ("wheel", "kerbs", "controls.ini", "FF_ENHANCEMENT", "CURBS", "pct", "Kerb effect", None),
    ("wheel", "road", "controls.ini", "FF_ENHANCEMENT", "ROAD", "pct", "Road effect", None),
    ("wheel", "slips", "controls.ini", "FF_ENHANCEMENT", "SLIPS", "pct", "Slip effect", None),
    ("wheel", "lock", "controls.ini", "STEER", "LOCK", "range", "Steering lock", (180, 1080, 10, "°")),
    # VR
    ("vr", "vr_res", "oculus.ini", "SETTINGS", "PIXEL_PER_DISPLAY", "range", "Render resolution",
     (0.6, 2.0, 0.05, "×")),
    ("vr", "vr_mirror", "oculus.ini", "MIRROR_TEXTURE", "ENABLED", "switch", "Show the headset view on the monitor",
     None),
    # gameplay
    ("gameplay", "mph", "gameplay.ini", "OPTIONS", "USE_MPH", "switch", "Miles per hour", None),
    ("gameplay", "vmirror", "gameplay.ini", "VIRTUAL_MIRROR", "ACTIVE", "switch", "Virtual mirror", None),
    ("gameplay", "damage_hud", "gameplay.ini", "DAMAGE_DISPLAYER", "IS_ACTIVE", "switch", "Damage display", None),
    ("gameplay", "delta", "gameplay.ini", "TIME_DIFFERENCE", "IS_ACTIVE", "switch", "Time difference display", None),
]
BY_ID = {s[1]: s for s in SCHEMA}


def _path(name: str) -> Path:
    return ac.cfg_dir() / name


def read_value(text: str, section: str, key: str) -> str | None:
    m = re.search(rf"(?ms)^\[{re.escape(section)}\][^\[]*?^{re.escape(key)}\s*=\s*([^\r\n;]*)", text)
    return m.group(1).strip() if m else None


def write_value(text: str, section: str, key: str, value: str) -> str:
    """text with section/key set to value (formatting, comments and other keys untouched)."""
    pat = rf"(?ms)(^\[{re.escape(section)}\][^\[]*?^{re.escape(key)}\s*=[ \t]*)([^\r\n;]*?)([ \t]*(;[^\r\n]*)?)(?=\r?\n|\Z)"
    new, n = re.subn(pat, lambda m: m.group(1) + value + m.group(3), text, count=1)
    if n:
        return new
    nl = "\r\n" if "\r\n" in text else "\n"
    sec = re.search(rf"(?m)^\[{re.escape(section)}\][^\r\n]*\r?\n", text)
    if sec:
        return text[:sec.end()] + f"{key}={value}{nl}" + text[sec.end():]
    return text.rstrip() + f"{nl}{nl}[{section}]{nl}{key}={value}{nl}"


def _fmt(kind, extra, v) -> str:
    if kind == "switch":
        return "1" if v in (True, 1, "1", "true") else "0"
    if kind == "select":
        v = str(v)
        if v not in {o for o, _ in extra}:
            raise ValueError(v)
        return v
    lo, hi = (0.0, 1.0) if kind == "pct" else (extra[0], extra[1])
    x = min(max(float(v), lo), hi)
    return str(int(x)) if float(x).is_integer() and kind == "range" and extra[2] >= 1 else f"{x:.3g}"


def read_all() -> dict:
    """{id: value} for every setting whose file exists (switch -> bool, pct/range -> float)."""
    texts, out = {}, {}
    for group, sid, file, section, key, kind, label, extra in SCHEMA:
        if file not in texts:
            p = _path(file)
            texts[file] = p.read_text(encoding="utf-8", errors="ignore") if p.exists() else None
        if texts[file] is None:
            continue
        v = read_value(texts[file], section, key)
        if v is None:
            continue
        try:
            if kind == "switch":
                out[sid] = v not in ("0", "")
            elif kind == "select":
                opts = [o for o, _ in extra]
                # nearest option (FPS_CAP_MS=8.333 is the 120 fps entry)
                out[sid] = v if v in opts else min(opts, key=lambda o: abs(float(o) - float(v)))
            else:
                out[sid] = float(v)
        except ValueError:
            out[sid] = v
    return out


def write(values: dict) -> dict:
    """Write {id: value}; returns what was written. Files are changed only where a value differs."""
    by_file: dict[str, list] = {}
    for sid, v in values.items():
        s = BY_ID.get(sid)
        if s is None:
            raise KeyError(sid)
        by_file.setdefault(s[2], []).append((s, _fmt(s[5], s[7], v)))
    written = {}
    for file, edits in by_file.items():
        for p in (_path(file), _path(file + ".irlmap-backup")):
            if not p.exists():
                continue
            text = p.read_text(encoding="utf-8", errors="ignore")
            new = text
            for s, value in edits:
                written[s[1]] = value
                old = read_value(new, s[3], s[4])
                try:
                    if old is not None and float(old) == float(value):
                        continue   # same number (0.50 vs 0.5): leave the file as it is
                except ValueError:
                    if old == value:
                        continue
                new = write_value(new, s[3], s[4], value)
            if new != text:
                ac.safe_write(p, new)
    return written


def schema() -> list[dict]:
    out = []
    for group, sid, file, section, key, kind, label, extra in SCHEMA:
        d = {"group": group, "id": sid, "kind": kind, "label": label, "file": file}
        if kind == "select":
            d["options"] = [{"value": o, "label": lab} for o, lab in extra]
        elif kind == "range":
            d["min"], d["max"], d["step"], d["unit"] = extra
        out.append(d)
    return out


def restore_originals() -> list[str]:
    """Put back every config file irlmap ever changed (race.ini, controls/assists of keyboard mode,
    the post-processing filter and VR mode in video.ini). Returns the files restored."""
    done = []
    cfg = ac.cfg_dir()
    for name in ("race.ini", "controls.ini", "assists.ini"):
        b = cfg / f"{name}.irlmap-backup"
        if b.exists():
            ac.safe_write(cfg / name, b.read_bytes())
            b.unlink()
            done.append(name)
    b = cfg / "video.ini.irlmap-backup"
    if b.exists():
        orig = b.read_text(encoding="utf-8", errors="ignore")
        video = cfg / "video.ini"
        text = video.read_text(encoding="utf-8", errors="ignore")
        for section, key in (("POST_PROCESS", "FILTER"), ("CAMERA", "MODE")):
            v = read_value(orig, section, key)
            if v is not None:
                text = write_value(text, section, key, v)
        ac.safe_write(video, text)
        done.append("video.ini")
    return done
