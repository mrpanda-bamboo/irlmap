import configparser

from irlmap import weather


def test_old_settings_keep_their_weather():
    assert weather.resolve("3_clear") == "clear" and weather.resolve("7_heavy_clouds") == "overcast"
    assert weather.resolve("nonsense") == "clear" and weather.resolve(None) == "clear"


def test_race_ini_has_type_and_preset():
    p = configparser.ConfigParser()
    p.read_string(weather.race_ini("rain"))
    assert p["WEATHER"]["__CM_WEATHER_TYPE"] == "7" and p["WEATHER"]["NAME"]
    kinds = [v[1] for v in weather.KINDS.values()]
    assert len(set(kinds)) == len(kinds)          # every choice looks different


def test_rain_is_slippery():
    assert weather.grip("clear", 98) == 98 and weather.grip("storm", 98) < weather.grip("light_rain", 98) < 98


def test_missing_weather_script_is_replaced(tmp_path):
    root, cfg = tmp_path / "ac", tmp_path / "cfg"
    (root / "extension" / "weather-controllers" / "base").mkdir(parents=True)
    (root / "extension" / "weather" / "base").mkdir(parents=True)
    cfg.mkdir()
    f = cfg / "weather_fx.ini"
    f.write_bytes(b"[BASIC]\r\nCONTROLLER=gone static\r\nIMPLEMENTATION=base ; x\r\n")
    assert weather.repair(cfg, root)
    assert f.read_bytes() == b"[BASIC]\r\nCONTROLLER=base\r\nIMPLEMENTATION=base ; x\r\n"
    assert not weather.repair(cfg, root)
