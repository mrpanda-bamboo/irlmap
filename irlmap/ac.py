"""Assetto Corsa installation: discovery, track and car lists, and launching a session."""

from __future__ import annotations

import configparser
import ctypes
import json
import os
import re
import subprocess
from ctypes import wintypes
from pathlib import Path

MARKER = "irlmap"


def _steam_libraries():
    roots = [Path(r"C:\Program Files (x86)\Steam")]
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as k:
            roots.insert(0, Path(winreg.QueryValueEx(k, "SteamPath")[0]))
    except (OSError, ImportError):
        pass
    libs = []
    for r in roots:
        vdf = r / "steamapps" / "libraryfolders.vdf"
        if vdf.exists():
            libs += [Path(p.replace("\\\\", "\\")) for p in re.findall(r'"path"\s+"([^"]+)"', vdf.read_text(errors="ignore"))]
        libs.append(r)
    return list(dict.fromkeys(libs))


ROOT_OVERRIDE: Path | None = None    # chosen by hand in the launcher (Settings > Assetto Corsa)


def valid_root(path) -> Path | None:
    """The AC folder for a path the user picked: the folder itself or acs.exe / AssettoCorsa.exe in it."""
    if not path:
        return None
    p = Path(path)
    if p.suffix.lower() == ".exe":
        p = p.parent
    return p if (p / "acs.exe").exists() else None


def ac_root() -> Path | None:
    if ROOT_OVERRIDE is not None and (ROOT_OVERRIDE / "acs.exe").exists():
        return ROOT_OVERRIDE
    for lib in _steam_libraries():
        p = lib / "steamapps" / "common" / "assettocorsa"
        if (p / "acs.exe").exists():
            return p
    return None


def documents() -> Path:
    """The real Documents folder (may be redirected to OneDrive)."""
    buf = ctypes.create_unicode_buffer(wintypes.MAX_PATH)
    ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, buf)  # CSIDL_PERSONAL
    return Path(buf.value)


def cfg_dir() -> Path:
    return documents() / "Assetto Corsa" / "cfg"


def tracks_dir() -> Path:
    return ac_root() / "content" / "tracks"


def _ui(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig", errors="ignore"), strict=False)
    except Exception:
        return {}


def our_tracks() -> list[dict]:
    """Tracks built by irlmap, newest first."""
    out = []
    root = tracks_dir()
    for d in root.iterdir() if root.exists() else []:
        meta = d / "irlmap.json"
        if meta.exists():
            try:     # (one half-written track must not hide all the others)
                info = json.loads(meta.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(info, dict):
                continue
            info["id"] = d.name
            info["preview"] = (d / "ui" / "preview.png").exists()
            info["mtime"] = meta.stat().st_mtime
            out.append(info)
    return sorted(out, key=lambda t: -t["mtime"])


FORMULA_IDS = {"tatuusfa1", "lotus_exos_125", "lotus_exos_125_s1", "lotus_49", "lotus_98t", "ferrari_312t",
               "ks_ferrari_sf15t", "ks_ferrari_sf70h", "ks_ferrari_f2004", "ks_ferrari_f138", "ks_lotus_25",
               "ks_lotus_72d", "rss_formula_hybrid_2021"}


def _category(car_id: str, info: dict) -> str:
    tags = {t.lower().lstrip("#") for t in info.get("tags", []) if isinstance(t, str)}
    cls = str(info.get("class", "")).lower()
    if car_id in FORMULA_IDS or tags & {"singleseater", "single seater", "open wheeler", "formula"}:
        return "formula"
    if "drift" in tags:
        return "drift"
    if cls == "race":
        return "race"
    if tags & {"supercars", "supercar", "hypercars", "hypercar"}:
        return "super"
    if "vintage" in tags:
        return "vintage"
    return "street"


def _skins(d: Path) -> list[dict]:
    out = []
    for p in sorted((d / "skins").iterdir()) if (d / "skins").exists() else []:
        if p.is_dir():
            ui = _ui(p / "ui_skin.json")
            out.append({"id": p.name, "name": ui.get("skinname") or p.name.replace("_", " ").strip().title(),
                        "livery": (p / "livery.png").exists()})
    return out


def _cars_fingerprint(root: Path) -> str:
    """Changes when a car or a skin is added, removed or updated (folder modification times)."""
    import hashlib
    h = hashlib.md5()
    for d in sorted(os.scandir(root), key=lambda e: e.name):
        if d.is_dir():
            s = os.path.join(d.path, "skins")
            h.update(f"{d.name}:{int(d.stat().st_mtime)}:{int(os.stat(s).st_mtime) if os.path.isdir(s) else 0};"
                     .encode())
    return h.hexdigest()


def cars(include_locked: bool = False) -> list[dict]:
    """Installed cars (cached on disk: reading ~300 car folders took 4 s at every launcher start).
    With include_locked, DLC cars that are not owned (only ui/ shipped) are listed too."""
    from . import DATA_ROOT
    root = ac_root() / "content" / "cars"
    cache = DATA_ROOT / "cache" / "cars.json"
    key = f"{include_locked}:{_cars_fingerprint(root)}"
    try:
        c = json.loads(cache.read_text(encoding="utf-8"))
        if c.get("key") == key:
            return c["cars"]
    except (OSError, ValueError):
        pass
    out = _scan_cars(root, include_locked)
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"key": key, "cars": out}), encoding="utf-8")
    except OSError:
        pass
    return out


def _scan_cars(root: Path, include_locked: bool) -> list[dict]:
    out = []
    for d in sorted(root.iterdir()):
        ui = d / "ui" / "ui_car.json"
        if not ui.exists():
            ui = d / "ui" / "dlc_ui_car.json"   # DLC that is not owned: only the store card is shipped
            if not ui.exists():
                continue
        installed = ((d / "data.acd").exists() or (d / "data").exists()) and any(d.glob("*.kn5"))
        if not installed and not include_locked:
            continue
        info = _ui(ui)
        skins = _skins(d)
        if installed and not skins:
            continue
        specs = info.get("specs", {}) if isinstance(info.get("specs"), dict) else {}
        out.append({"id": d.name, "name": info.get("name", d.name), "brand": info.get("brand", ""),
                    "class": info.get("class", ""), "category": _category(d.name, info), "skins": skins,
                    "bhp": specs.get("bhp", ""), "weight": specs.get("weight", ""),
                    "topspeed": specs.get("topspeed", ""), "year": info.get("year", ""), "installed": installed,
                    "store": "" if installed else info.get("url", "")})
    return out


def car_preview(car: str, skin: str) -> Path | None:
    d = ac_root() / "content" / "cars" / car
    for p in (d / "skins" / skin / "preview.jpg", d / "ui" / "dlc_preview.png", d / "ui" / "badge.png"):
        if p.exists():
            return p
    return None


def car_livery(car: str, skin: str) -> Path | None:
    p = ac_root() / "content" / "cars" / car / "skins" / skin / "livery.png"
    return p if p.exists() else None


def _process_running(name: str) -> bool:
    """Is a process with this exe name running? (psutil: ~5 ms; tasklist took ~80 ms per call)"""
    name = name.lower()
    try:
        import psutil
        return any((p.info["name"] or "").lower() == name for p in psutil.process_iter(["name"]))
    except ImportError:
        pass
    try:
        out = subprocess.run(["tasklist", "/FI", f"IMAGENAME eq {name}", "/NH"], capture_output=True,
                             text=True, creationflags=0x08000000).stdout
        return name in out.lower()
    except Exception:
        return False


def is_running() -> bool:
    return _process_running("acs.exe")


APP_SRC = Path(__file__).resolve().parent / "acapp"


def install_apps() -> list[str]:
    """Copy irlmap's CSP Lua apps (free camera) into assettocorsa/apps/lua, updating older copies."""
    import shutil
    dest_root = ac_root() / "apps" / "lua"
    done = []
    for src in APP_SRC.iterdir():
        if not src.is_dir():
            continue
        dest = dest_root / src.name
        for f in sorted(src.rglob("*")):     # sub folders too (the timer's arch models)
            if not f.is_file():
                continue
            target = dest / f.relative_to(src)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists() or target.read_bytes() != f.read_bytes():
                shutil.copy2(f, target)
        done.append(src.name)
    return done


FILTER = "irlmap_cinematic"
# Changes against Kunos' "movie" filter: softer saturation without the sepia cast, more contrast,
# a slightly warm white point, a visible vignette and a subtle depth of field.
# Fixed exposure with a film-like (sensitometric) curve: auto exposure under CSP's WeatherFX
# overexposed the bright aerial-photo ground, and LinearClamped clipped every highlight to white.
FILTER_TWEAKS = {"SATURATION": "1.15", "CONTRAST": "1.08", "SEPIA": "0.0", "COLOR_TEMP": "6400",
                 "WHITE_BALANCE": "6500", "STRENGTH": "0.30", "APERTURE_F_NUMBER": "11",
                 "GAMMA": "1.0", "AUTO_EXPOSURE/ENABLED": "0", "EXPOSURE": "0.26", "FUNCTION": "2",
                 "LUMINANCE": "1.0", "LATERAL_DISPERSION": "0.002,0.002", "FIXED_WIDTH": "0"}


def install_filter() -> str:
    """Write the irlmap cinematic post-processing filter next to Kunos' filters."""
    d = ac_root() / "system" / "cfg" / "ppfilters"
    src = d / "movie.ini"
    if not src.exists():
        return ""
    lines, section = [], ""
    for line in src.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("["):
            section = line.strip()[1:-1]
        key = line.split("=", 1)[0].strip()
        if "=" in line:   # tweak keys are "KEY" (any section) or "SECTION/KEY"
            value = FILTER_TWEAKS.get(f"{section}/{key}", FILTER_TWEAKS.get(key))
            if value is not None:
                line = f"{key}={value}"
        lines.append(line)
    text = "; irlmap cinematic look (generated from movie.ini)\n" + "\n".join(lines) + "\n"
    target = d / f"{FILTER}.ini"
    if not target.exists() or target.read_text(encoding="utf-8", errors="ignore") != text:
        target.write_text(text, encoding="utf-8")
    return FILTER


def set_filter(name: str) -> None:
    """Select the post-processing filter in video.ini (a backup of the original is kept once)."""
    video = cfg_dir() / "video.ini"
    if not video.exists() or not name:
        return
    text = video.read_text(encoding="utf-8", errors="ignore")
    backup = cfg_dir() / "video.ini.irlmap-backup"
    if not backup.exists():
        safe_write(backup, text)
    new, n = re.subn(r"(?ms)(^\[POST_PROCESS\][^\[]*?^FILTER=)[^\r\n]*", lambda m: m.group(1) + name, text)
    if n and new != text:
        safe_write(video, new)


# --- AC config files: written atomically, repaired when a crash left them empty ---------------------
CFG_FILES = ("video.ini", "controls.ini", "assists.ini", "race.ini", "gameplay.ini", "audio.ini")


def safe_write(path, data) -> None:
    """Write a file so that a crash or power loss leaves either the old or the new file, never a file
    full of zero bytes (2026-12-17: video.ini was zeroed by a hard power-off and AC could not start:
    "Failed to create texture ... Creation parameters aren't valid")."""
    path = Path(path)
    raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
    tmp = path.with_name(path.name + ".irlmap-tmp")
    with open(tmp, "wb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    for left in range(19, -1, -1):          # (a virus scanner or OneDrive may hold it for a moment)
        try:
            return os.replace(tmp, path)
        except PermissionError:
            if not left:
                raise
            time.sleep(0.05)


def cfg_broken(path) -> bool:
    """Empty, zero-filled or without any [SECTION]: what a crash leaves behind."""
    try:
        raw = Path(path).read_bytes()
    except OSError:
        return False
    text = raw.replace(b"\0", b"").strip()
    return b"\0" in raw or not text or b"[" not in text


def repair_cfg() -> list[str]:
    """Put back AC config files that a crash left broken: from irlmap's backup, else AC's own .bak.
    The broken file is kept as <name>.broken_<date>. Returns the names repaired."""
    import datetime
    done = []
    cfg = cfg_dir()
    stamp = datetime.date.today().isoformat()
    for name in CFG_FILES:
        path = cfg / name
        if not path.exists() or not cfg_broken(path):
            continue
        for src in (cfg / f"{name}.irlmap-backup", cfg / f"{name}.bak"):
            if src.exists() and not cfg_broken(src):
                os.replace(path, cfg / f"{name}.broken_{stamp}")
                safe_write(path, src.read_bytes())
                done.append(name)
                break
    return done


VR_MODES = {"off": "DEFAULT", "oculus": "OCULUS", "openvr": "OPENVR"}
VR_RUNTIMES = {"oculus": ("OVRServer_x64.exe",), "openvr": ("vrserver.exe", "vrmonitor.exe")}


def vr_mode() -> str:
    """How AC starts: "off" (screen), "oculus" (Meta Quest via Link / Air Link) or "openvr"
    (SteamVR: Index, Vive, Pico, Windows Mixed Reality, Quest via Steam Link / Virtual Desktop)."""
    video = cfg_dir() / "video.ini"
    if not video.exists():
        return "off"
    m = re.search(r"(?ms)^\[CAMERA\][^\[]*?^MODE=([^\r\n]*)", video.read_text(encoding="utf-8", errors="ignore"))
    mode = m.group(1).strip().upper() if m else ""
    return {"OCULUS": "oculus", "OPENVR": "openvr"}.get(mode, "off")


def set_vr(mode) -> None:
    """Start AC in VR or on the screen. mode: "off" / "oculus" / "openvr" (True = "oculus")."""
    mode = {True: "oculus", False: "off", None: "off"}.get(mode, mode)
    if mode not in VR_MODES:
        raise ValueError(f"Unknown VR mode {mode!r}")
    video = cfg_dir() / "video.ini"
    if not video.exists() or vr_mode() == mode:
        return
    text = video.read_text(encoding="utf-8", errors="ignore")
    backup = cfg_dir() / "video.ini.irlmap-backup"
    if not backup.exists():
        safe_write(backup, text)
    value = VR_MODES[mode]
    new, n = re.subn(r"(?ms)(^\[CAMERA\][^\[]*?^MODE=)[^\r\n]*", lambda m: m.group(1) + value, text)
    if not n:
        new = text.rstrip() + f"\n\n[CAMERA]\nMODE={value}\n"
    safe_write(video, new)


def vr_runtime(mode="oculus") -> bool:
    """Is the runtime of this VR mode running (Meta Horizon Link / SteamVR)? AC needs it to start in VR."""
    mode = "oculus" if mode is True else mode
    return any(_process_running(p) for p in VR_RUNTIMES.get(mode, ()))


def original_filter() -> str:
    """The filter that was selected before irlmap switched to its own one."""
    backup = cfg_dir() / "video.ini.irlmap-backup"
    if backup.exists():
        m = re.search(r"(?ms)^\[POST_PROCESS\][^\[]*?^FILTER=([^\r\n]*)",
                      backup.read_text(encoding="utf-8", errors="ignore"))
        if m and m.group(1).strip() != FILTER:
            return m.group(1).strip()
    return "default"


# Controls. "wheel": the user's own controls.ini, untouched. "keyboard": irlmap's key bindings
# (Settings > Controls, Windows virtual-key codes as AC uses them) with automatic gears and clutch.
# "gamepad": AC's Xbox controller mode. The user's files are backed up once and put back for "wheel".
DEFAULT_KEYS = {"GAS": 0x57, "BRAKE": 0x53, "LEFT": 0x41, "RIGHT": 0x44, "GEARUP": 0x45, "GEARDN": 0x51,
                "HANDBRAKE": 0x20}
KEYBOARD_ASSISTS = {"AUTO_SHIFTER": "1", "AUTO_CLUTCH": "1", "AUTO_BLIP": "1"}
KEYS = {k: f"0x{v:02X}" for k, v in DEFAULT_KEYS.items() if k in ("GAS", "BRAKE", "LEFT", "RIGHT")}


def _swap_ini(name: str, edits: dict | None) -> None:
    """edits: {(section, key): value} applied on top of the user's file (backup kept once);
    None puts the backup back."""
    path, backup = cfg_dir() / name, cfg_dir() / f"{name}.irlmap-backup"
    if edits is None:
        if backup.exists():
            safe_write(path, backup.read_bytes())
            backup.unlink()
        return
    if not path.exists():
        return
    if not backup.exists():
        safe_write(backup, path.read_bytes())
    text = backup.read_text(encoding="utf-8", errors="ignore")
    for (section, key), value in edits.items():
        pat = rf"(?ms)(^\[{section}\][^\[]*?^{key}=)[^\n]*"
        text, n = re.subn(pat, lambda m: m.group(1) + value, text)
        if not n:   # key missing: add it to the section (or a new section)
            sec = re.search(rf"(?m)^\[{section}\][^\n]*\n", text)
            text = (text[:sec.end()] + f"{key}={value}\n" + text[sec.end():]) if sec else \
                text + f"\n[{section}]\n{key}={value}\n"
    safe_write(path, text)


def _bound_to(codes) -> list[str]:
    """Sections of the user's controls.ini whose KEY is one of `codes` (e.g. GLANCEBACK on W)."""
    path, backup = cfg_dir() / "controls.ini", cfg_dir() / "controls.ini.irlmap-backup"
    src = backup if backup.exists() else path
    if not src.exists():
        return []
    out, sec = [], None
    for line in src.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = re.match(r"\s*\[(.+?)\]", line)
        if m:
            sec = m.group(1)
            continue
        m = re.match(r"\s*KEY\s*=\s*(0x[0-9a-fA-F]+|\d+)", line)
        if m and sec and sec != "KEYBOARD" and int(m.group(1), 0) in codes:
            out.append(sec)
    return out


def set_input(mode="wheel", keys: dict | None = None) -> None:
    """mode: "wheel" / "keyboard" / "gamepad" (True = keyboard, False = wheel)."""
    mode = {True: "keyboard", False: "wheel"}.get(mode, mode)
    if mode == "keyboard":
        k = {**DEFAULT_KEYS, **{n: int(v) for n, v in (keys or {}).items() if n in DEFAULT_KEYS}}
        edits = {("HEADER", "INPUT_METHOD"): "KEYBOARD", ("ADVANCED", "COMBINE_WITH_KEYBOARD_CONTROL"): "0"}
        edits.update({("KEYBOARD", n): f"0x{k[n]:02X}" for n in ("GAS", "BRAKE", "LEFT", "RIGHT")})
        edits.update({(n, "KEY"): f"0x{k[n]:02X}" for n in ("GEARUP", "GEARDN", "HANDBRAKE")})
        used = set(k.values())
        edits.update({(sec, "KEY"): "-1 ; irlmap keyboard mode: key used for driving"
                      for sec in _bound_to(used) if sec not in DEFAULT_KEYS})
        _swap_ini("controls.ini", edits)
        _swap_ini("assists.ini", {("ASSISTS", n): v for n, v in KEYBOARD_ASSISTS.items()})
    elif mode == "gamepad":
        _swap_ini("controls.ini", {("HEADER", "INPUT_METHOD"): "X360"})
        _swap_ini("assists.ini", None)
    else:
        _swap_ini("controls.ini", None)
        _swap_ini("assists.ini", None)


SESSION_DEFAULTS = {"nation": "SUI", "time_mult": 1, "ambient": 20, "grip": 100, "penalties": False}


def write_app_config(app: str, config: dict) -> None:
    """Settings for one of irlmap's Lua apps, read by the app from its own folder (config.json)."""
    d = ac_root() / "apps" / "lua" / app
    d.mkdir(parents=True, exist_ok=True)
    text = json.dumps(config)
    p = d / "config.json"
    if not p.exists() or p.read_text(encoding="utf-8", errors="ignore") != text:
        p.write_text(text, encoding="utf-8")


def launch(track: str, car: str, skin: str, *, driver="Driver", time_of_day_min=13 * 60,
           weather="clear", layout="", cinematic=True, keyboard=False, vr=None, session=None, hud=None,
           keys=None, traffic=None, traffic_level=""):
    """Write race.ini for a practice session and start acs.exe (Steam must be running).

    Also installs irlmap's in-game apps, selects the cinematic filter (or the user's own one when
    cinematic is False) and sets the controls (keyboard: "wheel" / "keyboard" / "gamepad", keys: the
    keyboard bindings). vr: "off" / "oculus" / "openvr" or None (as AC is set up). session: see SESSION_DEFAULTS;
    hud: config of the in-game apps ({"speedo": {...}, "timer": {...}}). traffic: [(car, skin), ...] AI cars
    that the irlmap Traffic app drives as road traffic (they need AC_PIT_k places on the track)."""
    ses = {**SESSION_DEFAULTS, **(session or {})}
    from . import quiet
    from . import weather as weathers_
    quiet.restore(cfg_dir())   # (a killed test run may have left the sound off)
    fixed = repair_cfg()   # a crash may have left video.ini etc. full of zero bytes
    if fixed:
        print(f"Repaired broken AC settings: {', '.join(fixed)}", flush=True)
    try:
        install_apps()
        for app, conf in (hud or {}).items():
            write_app_config("irlmap_hud" if app == "timer" else f"irlmap_{app}", conf)
        write_app_config("irlmap_traffic", {"traffic": bool(traffic), "cars": len(traffic or []),
                                            "level": traffic_level or ("normal" if traffic else "off")})
        set_filter(install_filter() if cinematic else original_filter())
        set_input(keyboard, keys)
        if vr is not None:
            set_vr(vr)
        hide_crew()
        write_app_config("irlmap_weather", weathers_.app_config(weather))
        if weathers_.repair(cfg_dir() / "extension", ac_root()):
            print("Weather: the selected weather script is not installed, back to the one of the patch", flush=True)
    except OSError:
        pass   # never block the start because of an optional extra
    cfg = cfg_dir()
    cfg.mkdir(parents=True, exist_ok=True)
    race = cfg / "race.ini"
    if race.exists() and not (cfg / "race.ini.irlmap-backup").exists():
        safe_write(cfg / "race.ini.irlmap-backup", race.read_bytes())
    sun_angle = (time_of_day_min - 13 * 60) / 60 * 16  # AC: -80..80 degrees around 08:00-18:00
    wind = ""
    if ses.get("wind") is not None:    # (films: 0 = the clouds stand still)
        wind = f"[WIND]\nSPEED_KMH_MIN={ses['wind']}\nSPEED_KMH_MAX={ses['wind']}\nDIRECTION_DEG=0\n\n"
    ini = f"""[RACE]
TRACK={track}
CONFIG_TRACK={layout}
MODEL={car}
MODEL_CONFIG=
CARS={1 + len(traffic or [])}
AI_LEVEL=100
FIXED_SETUP=0
PENALTIES={1 if ses["penalties"] else 0}
JUMP_START_PENALTY=0

[CAR_0]
SETUP=
SKIN={skin}
MODEL=-
MODEL_CONFIG=
BALLAST=0
RESTRICTOR=0
DRIVER_NAME={driver}
NATIONALITY={ses["nation"]}
NATION_CODE={ses["nation"]}
{traffic_ini(traffic)}
[SESSION_0]
NAME=Practice
TYPE=1
DURATION_MINUTES=0
SPAWN_SET=PIT

[LIGHTING]
SUN_ANGLE={sun_angle:.1f}
TIME_MULT={int(ses["time_mult"])}
CLOUD_SPEED=0.2

{weathers_.race_ini(weather)}
{wind}[TEMPERATURE]
AMBIENT={int(ses["ambient"])}
ROAD={int(ses["ambient"]) + 6}

[DYNAMIC_TRACK]
SESSION_START={weathers_.grip(weather, int(ses["grip"]))}
RANDOMNESS=0
LAP_GAIN=1
SESSION_TRANSFER=100

[GHOST_CAR]
RECORDING=0
PLAYING=0
LOAD=0
FILE=
ENABLED=0

[REPLAY]
FILENAME=
ACTIVE=0

[REMOTE]
ACTIVE=0

[RESTART]
ACTIVE=0

[HEADER]
VERSION=2

[OPTIONS]
USE_MPH={1 if mph() else 0}

[AUTOSPAWN]
ACTIVE=1

[BENCHMARK]
ACTIVE=0

[LAP_INVALIDATOR]
ALLOWED_TYRES_OUT=-1
"""
    safe_write(race, ini)
    root = ac_root()
    if not ensure_steam():
        raise SteamNotReady("Steam is not signed in")
    if not QUIET:
        return subprocess.Popen([str(root / "acs.exe")], cwd=str(root), creationflags=0x00000008)  # DETACHED_PROCESS
    quiet.apply(cfg)
    try:
        proc = subprocess.Popen([str(root / "acs.exe")], cwd=str(root), creationflags=0x00000008,
                                startupinfo=quiet.startup_info())
    except OSError:
        quiet.restore(cfg)
        raise
    quiet.watch(proc, cfg)
    return proc


def hide_crew() -> None:
    """No pit crews in practice sessions: AC puts four men with a PIT sign beside every car's pit place, and the
    pit places of the traffic cars lie on the street behind the start (user feedback, 2026-12-24). CSP option; crews in
    races and on race weekends stay."""
    path = cfg_dir() / "extension" / "track_adjustments.ini"
    text = path.read_bytes().decode("utf-8", errors="surrogateescape") if path.exists() else ""
    new, n = re.subn(r"(?ms)(^\[CREW\][^\[]*?^HIDE_IN_SINGLE_PRACTICE_SESSION=)[^\r\n]*", r"\g<1>1", text)
    if not n:
        line = "HIDE_IN_SINGLE_PRACTICE_SESSION=1"
        new, n = re.subn(r"(?m)^\[CREW\][^\r\n]*", lambda m: f"{m.group(0)}\n{line}", text, count=1)
        if not n:
            new = text.rstrip() + ("\n\n" if text.strip() else "") + f"[CREW]\n{line}\n"
    if new != text:
        path.parent.mkdir(parents=True, exist_ok=True)
        safe_write(path, new.encode("utf-8", errors="surrogateescape"))


QUIET = False    # set by the test tools: AC minimised and muted (irlmap/quiet.py)


class SteamNotReady(OSError):
    """Steam is not running or no account is signed in (yet): AC would stop with "Steam API has failed"."""


TEST_APPS = ("irlmap_probe", "qa_tlprobe")   # Lua apps of the test tools (tools/*test.py), never for driving


def remove_test_apps():
    """A test tool's probe app left in apps/lua shut AC down right after loading (2026-12-14): the launcher
    removes such apps before every drive."""
    import shutil
    root = ac_root()
    if root is None:
        return
    for name in TEST_APPS:
        p = root / "apps" / "lua" / name
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)


def steam_signed_in() -> bool:
    """Steam runs AND an account is signed in (HKCU\\Software\\Valve\\Steam\\ActiveProcess: pid of the
    client, ActiveUser = account id, 0 while Steam starts, restarts or has lost its connection).
    AC calls SteamAPI_Init at start: without a signed-in client it ends with "Race terminated: Steam API
    has failed to initialize" (Steam's log showed "LogonFailure No Connection" and a client restart
    right before every such failure, 2026-12-15/16)."""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam\ActiveProcess") as k:
            user = int(winreg.QueryValueEx(k, "ActiveUser")[0] or 0)
            pid = int(winreg.QueryValueEx(k, "pid")[0] or 0)
    except (OSError, ValueError, ImportError):
        return _process_running("steam.exe")        # (no registry: best guess)
    if not user or not pid:
        return False
    try:
        import psutil
        return psutil.pid_exists(pid) and "steam" in psutil.Process(pid).name().lower()
    except ImportError:
        return _process_running("steam.exe")
    except Exception:
        return False


def ensure_steam(wait=60.0):
    """Start Steam when it is not running and wait until an account is signed in (steam_signed_in).
    True when Steam is ready for AC."""
    import time
    if steam_signed_in():
        return True
    if not _process_running("steam.exe"):
        try:
            os.startfile("steam://open/main")
        except OSError:
            return False
    t0 = time.time()
    while time.time() - t0 < wait:
        if steam_signed_in():
            time.sleep(2.0)          # (the client finishes its start-up right after signing in)
            return True
        time.sleep(0.5)
    return False


TRAFFIC_LEVELS = {"off": 0, "light": 6, "normal": 12, "heavy": 18}
# everyday Kunos road cars (base game / free updates) used as traffic, the first installed ones win
TRAFFIC_MODELS = ["abarth500", "alfa_romeo_giulietta_qv", "ks_audi_a1s1", "bmw_1m", "ks_mazda_miata",
                  "ks_toyota_gt86", "ks_alfa_giulia_qv", "bmw_m3_e30", "ks_mazda_mx5_nd", "ks_volkswagen_golf_gti"]


def track_has_traffic(track: str) -> bool:
    """An irlmap road track with traffic lanes (built with generator 18 or later)."""
    root = ac_root()
    if not root:
        return False
    t = root / "content" / "tracks" / track
    return (t / "data" / "irlmap_lanes.json").exists()


def track_pits(track: str) -> int:
    """Number of pit places (AC_PIT_n) the track offers, from its ui_track.json."""
    try:
        ui = json.loads((ac_root() / "content" / "tracks" / track / "ui" / "ui_track.json").read_text(encoding="utf-8"))
        return int(ui.get("pitboxes", 1))
    except (OSError, ValueError, TypeError):
        return 1


def traffic_cars(level: str, track: str, installed=None, seed=None) -> list[tuple[str, str]]:
    """(model, skin) of the traffic cars for a traffic level on a track: none on tracks without lanes,
    at most one per free pit place, models from TRAFFIC_MODELS that are installed, skins mixed."""
    import random
    n = TRAFFIC_LEVELS.get(level or "off", 0)
    if not n or not track_has_traffic(track):
        return []
    n = min(n, track_pits(track) - 1)
    if installed is None:
        installed = {c["id"]: c for c in cars() if c.get("installed", True)}
    models = [m for m in TRAFFIC_MODELS if m in installed and installed[m].get("skins")]
    if not models or n <= 0:
        return []
    rng = random.Random(seed)
    out = []
    for k in range(n):
        m = models[k % len(models)] if k < len(models) else rng.choice(models)
        skins = [s["id"] if isinstance(s, dict) else s for s in installed[m]["skins"]]
        out.append((m, rng.choice(skins)))
    rng.shuffle(out)
    return out


TRAFFIC_NAMES = ["Anna", "Beat", "Corinne", "Daniel", "Elena", "Fabian", "Gabi", "Hans", "Irene", "Jonas",
                 "Karin", "Lukas", "Marco", "Nina", "Oliver", "Petra", "Reto", "Sandra", "Thomas", "Ursula"]


def traffic_ini(traffic) -> str:
    """race.ini sections of the traffic cars (CAR_1 ...): AI drivers, named like locals."""
    out = []
    for k, (model, skin) in enumerate(traffic or [], start=1):
        out.append(f"""
[CAR_{k}]
MODEL={model}
SKIN={skin}
SETUP=
MODEL_CONFIG=
BALLAST=0
RESTRICTOR=0
AI_LEVEL=85
AI_AGGRESSION=0
DRIVER_NAME={TRAFFIC_NAMES[(k - 1) % len(TRAFFIC_NAMES)]}
NATIONALITY=SUI
NATION_CODE=SUI
""")
    return "".join(out)


def mph() -> bool:
    """Speed in mph (AC's own setting, gameplay.ini)."""
    p = cfg_dir() / "gameplay.ini"
    if not p.exists():
        return False
    m = re.search(r"(?ms)^\[OPTIONS\][^\[]*?^USE_MPH\s*=\s*(\d)", p.read_text(encoding="utf-8", errors="ignore"))
    return bool(m) and m.group(1) == "1"


def versions() -> dict:
    """Versions of Assetto Corsa and Custom Shaders Patch as installed."""
    out = {}
    root = ac_root()
    try:
        m = re.search(r"(?m)^LASTVER=(.+)$", (cfg_dir() / "launcher.ini").read_text(encoding="utf-8", errors="ignore"))
        out["content_manager"] = m.group(1).strip() if m else ""
    except OSError:
        pass
    try:
        text = (root / "extension" / "config" / "data_manifest.ini").read_text(encoding="utf-8", errors="ignore")
        m, b = re.search(r"(?m)^SHADERS_PATCH=(.+)$", text), re.search(r"(?m)^SHADERS_PATCH_BUILD=(.+)$", text)
        if m:
            out["csp"] = m.group(1).strip() + (f" (build {b.group(1).strip()})" if b else "")
    except OSError:
        pass
    return out


def last_log_lines(n=40) -> list[str]:
    p = documents() / "Assetto Corsa" / "logs" / "log.txt"
    if not p.exists():
        return []
    return p.read_text(encoding="utf-8", errors="ignore").splitlines()[-n:]


def read_ini(path: Path) -> configparser.ConfigParser:
    cp = configparser.ConfigParser(strict=False, interpolation=None)
    cp.optionxform = str
    cp.read(path, encoding="utf-8")
    return cp
