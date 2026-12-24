"""irlmap - real Swiss roads and places as drivable Assetto Corsa tracks."""

from .version import VERSION as __version__  # noqa: E402,F401

import sys as _sys
from pathlib import Path as _Path

# Writable data (download cache, launcher settings): next to irlmap.exe when frozen by PyInstaller,
# otherwise the project folder. Bundled files (Lua apps, web UI) stay next to the modules.
DATA_ROOT = (_Path(_sys.executable).resolve().parent if getattr(_sys, "frozen", False)
             else _Path(__file__).resolve().parent.parent)
