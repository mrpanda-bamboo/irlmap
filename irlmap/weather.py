"""Weather for the drive. AC itself only knows its seven sky presets; the Custom Shaders Patch reads a weather type
from race.ini (sky, clouds, fog, light, thunder, rain sound). The free patch has no rain module (no drops, no wet
road), so irlmap's own app acapp/irlmap_weather draws rain and snow and makes the asphalt wet; less grip comes from
the track state in race.ini."""

from __future__ import annotations

import re

# id: (label, CSP weather type, AC sky preset without the patch, rain 0..1, snow 0..1, wet 0..1, grip factor)
KINDS = {
    "clear": ("Clear", 15, "3_clear", 0.0, 0.0, 0.0, 1.0),
    "few_clouds": ("Few clouds", 16, "4_mid_clear", 0.0, 0.0, 0.0, 1.0),
    "clouds": ("Cloudy", 18, "6_mid_clouds", 0.0, 0.0, 0.0, 1.0),
    "overcast": ("Overcast", 19, "7_heavy_clouds", 0.0, 0.0, 0.0, 1.0),
    "fog": ("Fog", 20, "1_heavy_fog", 0.0, 0.0, 0.25, 0.98),
    "light_rain": ("Light rain", 6, "7_heavy_clouds", 0.35, 0.0, 0.7, 0.90),
    "rain": ("Rain", 7, "7_heavy_clouds", 0.7, 0.0, 1.0, 0.84),
    "storm": ("Thunderstorm", 1, "7_heavy_clouds", 1.0, 0.0, 1.0, 0.80),
    "snow": ("Snow", 10, "7_heavy_clouds", 0.0, 0.8, 0.6, 0.72),
}
OLD = {"3_clear": "clear", "4_mid_clear": "few_clouds", "5_light_clouds": "few_clouds", "6_mid_clouds": "clouds",
       "7_heavy_clouds": "overcast", "1_heavy_fog": "fog", "2_light_fog": "fog"}


def resolve(name) -> str:
    """A weather id; settings of older versions hold the name of an AC preset."""
    name = str(name or "clear")
    return name if name in KINDS else OLD.get(name, "clear")


def choices() -> list[dict]:
    return [{"id": k, "label": v[0]} for k, v in KINDS.items()]


def race_ini(name) -> str:
    """The [WEATHER] section of race.ini."""
    _, kind, preset, *_ = KINDS[resolve(name)]
    return f"[WEATHER]\nNAME={preset}\n__CM_WEATHER_TYPE={kind}\n__CM_WEATHER_CONTROLLER=base\n"


def grip(name, percent) -> int:
    return max(50, int(round(percent * KINDS[resolve(name)][6])))


def app_config(name) -> dict:
    _, _, _, rain, snow, wet, _ = KINDS[resolve(name)]
    return {"kind": resolve(name), "rain": rain, "snow": snow, "wet": wet}


def repair(ext_cfg, root) -> bool:
    """A weather script chosen in the patch's settings that is not installed (left over from a removed add-on) leaves
    every weather the same: back to the script that comes with the patch. True if something was changed."""
    from .ac import safe_write
    path = ext_cfg / "weather_fx.ini"
    if not path.exists():
        return False
    text = path.read_bytes().decode("utf-8", errors="surrogateescape")
    new = text
    for key, folder in (("CONTROLLER", "weather-controllers"), ("IMPLEMENTATION", "weather")):
        m = re.search(rf"(?m)^{key}=([^\r\n;]*)", new)
        if m and m.group(1).strip() and not (root / "extension" / folder / m.group(1).strip()).is_dir():
            new = new[:m.start(1)] + "base" + new[m.end(1):]
    if new == text:
        return False
    backup = path.with_name(path.name + ".irlmap-backup")
    if not backup.exists():
        safe_write(backup, path.read_bytes())
    safe_write(path, new.encode("utf-8", errors="surrogateescape"))
    return True
