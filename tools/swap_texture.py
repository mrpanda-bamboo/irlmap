"""Puts a texture of the current code into finished tracks, without a rebuild:

    py tools/swap_texture.py fs_pump.dds <track> [...]"""
import os
import shutil
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from irlmap import ac, dds  # noqa: E402
from irlmap.scene import barriers  # noqa: E402
from tools.fix_mips import textures  # noqa: E402

MADE = {"fs_pump.dds": lambda: dds.encode_dxt1(barriers.pump_texture())}


def swap(path: Path, name: str, blob: bytes) -> bool:
    with open(path, "rb") as f:
        hit = next(((at, size) for n, at, size in textures(f) if n == name), None)
        if hit is None:
            return False
        at, size = hit
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as out:
            f.seek(0)
            left = at - 4
            while left:
                part = f.read(min(left, 1 << 24))
                out.write(part)
                left -= len(part)
            out.write(struct.pack("<i", len(blob)) + blob)
            f.seek(at + size)
            shutil.copyfileobj(f, out, 1 << 24)
    os.replace(tmp, path)
    return True


if __name__ == "__main__":
    if ac.is_running():
        raise SystemExit("Assetto Corsa is running: not touched")
    name, blob = sys.argv[1], MADE[sys.argv[1]]()
    for t in sys.argv[2:]:
        done = [p.name for p in sorted((ac.ac_root() / "content" / "tracks" / t).glob("*.kn5")) if swap(p, name, blob)]
        print(t, "->", ", ".join(done) or "has no such texture", flush=True)
