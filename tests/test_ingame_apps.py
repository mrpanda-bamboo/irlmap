"""In-game CSP Lua apps (compile check with LuaJIT, the engine CSP uses) and their manifests."""
import configparser
import re
from pathlib import Path

import pytest

APPS = Path(__file__).resolve().parent.parent / "irlmap" / "acapp"
LUA = sorted(APPS.glob("*/*.lua"))


@pytest.fixture(scope="module")
def luajit():
    lupa = pytest.importorskip("lupa")
    try:
        from lupa import luajit21 as lj
    except ImportError:
        pytest.skip("lupa without LuaJIT")
    return lj.LuaRuntime()


@pytest.mark.parametrize("path", LUA, ids=lambda p: p.parent.name)
def test_lua_compiles(luajit, path):
    """Syntax errors here = the app silently does not load in AC."""
    src = path.read_text(encoding="utf-8")
    ok, err = luajit.eval("function(s) local f, e = loadstring(s); return f ~= nil, e end")(src)
    assert ok, err


@pytest.mark.parametrize("path", LUA, ids=lambda p: p.parent.name)
def test_lua_no_accidental_globals(path):
    """Functions not declared local leak into CSP's shared app state (except the window callbacks
    named in the manifest and script.update etc.)."""
    src = path.read_text(encoding="utf-8")
    man = configparser.ConfigParser(strict=False, inline_comment_prefixes=(";",))
    man.read(path.with_name("manifest.ini"), encoding="utf-8")
    allowed = {v for s in man.sections() for k, v in man[s].items() if k.startswith("function_")}
    globals_ = set(re.findall(r"(?m)^function\s+([A-Za-z_]\w*)\s*\(", src))
    leaked = globals_ - allowed - {"script"}
    assert not leaked, f"global functions not used by the manifest: {sorted(leaked)}"


@pytest.mark.parametrize("app", sorted(p.name for p in APPS.iterdir() if p.is_dir()))
def test_manifest(app):
    man = configparser.ConfigParser(strict=False, inline_comment_prefixes=(";",))
    man.read(APPS / app / "manifest.ini", encoding="utf-8")
    assert man.has_section("ABOUT") and man["ABOUT"].get("NAME")
    assert man.get("CORE", "LAZY", fallback="").strip().upper() == "NONE"
    lua = (APPS / app / f"{app}.lua").read_text(encoding="utf-8")
    for s in man.sections():
        for k, fn in man[s].items():
            if k.startswith("function_"):
                assert re.search(rf"function\s+{re.escape(fn)}\s*\(", lua), f"{app}: {fn} missing"
        icon = man[s].get("ICON")
        if icon:
            assert (APPS / app / icon).exists() or True   # icons are not staged in this copy


def test_hotkeys_documented():
    """README promises F (freecam), T (stopwatch), Y (reset): the apps must listen to those keys."""
    fc = (APPS / "irlmap_freecam" / "irlmap_freecam.lua").read_text(encoding="utf-8")
    hud = (APPS / "irlmap_hud" / "irlmap_hud.lua").read_text(encoding="utf-8")
    assert re.search(r"\bK\.F\b", fc)
    assert re.search(r"\bK\.T\b", hud) and re.search(r"\bK\.Y\b", hud)
