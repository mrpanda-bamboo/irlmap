"""Repairs the mip levels of the road textures (BC3) inside finished tracks, without a rebuild (2026-12-23:
they were black, see dds._half). Same byte sizes, so only those bytes of the .kn5 files change.
usage: py tools/fix_mips.py [--check] <track> [...]"""
import io
import os
import shutil
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from irlmap import dds  # noqa: E402

TRACKS = Path(r"C:\Program Files (x86)\Steam\steamapps\common\assettocorsa\content\tracks")


def textures(f):
    """(name, offset, size) of the textures of an open kn5."""
    assert f.read(6) == b"sc6969"
    if struct.unpack("<i", f.read(4))[0] > 5:
        f.read(4)
    out = []
    for _ in range(struct.unpack("<i", f.read(4))[0]):
        f.read(4)
        name = f.read(struct.unpack("<i", f.read(4))[0]).decode()
        size = struct.unpack("<i", f.read(4))[0]
        out.append((name, f.tell(), size))
        f.seek(size, 1)
    return out


def repaired(blob):
    """The blob with new lower mips, or None when they are fine."""
    im = Image.open(io.BytesIO(blob)).convert("RGBA")
    top = im.width // 4 * (im.height // 4) * 16
    a = np.asarray(im).astype(float)
    second = np.frombuffer(blob, np.uint8, im.width // 8 * (im.height // 8) * 16, 128 + top).reshape(-1, 16)
    if a[..., :3].mean() < 8 or (second[:, 8:12].max(axis=1) == 0).mean() < 0.2:
        return None
    new = dds.encode_dxt5(im)
    assert len(new) == len(blob) and new[:128] == blob[:128]
    return blob[:128 + top] + new[128 + top:]


def main():
    check = "--check" in sys.argv
    for t in [a for a in sys.argv[1:] if not a.startswith("-")]:
        n = 0
        for p in sorted((TRACKS / t).glob("*.kn5")):
            todo = []
            with open(p, "rb") as f:
                for name, at, size in textures(f):
                    f.seek(at)
                    b = f.read(size)
                    if b[84:88] == b"DXT5":
                        r = repaired(b)
                        if r is not None:
                            todo.append((at, r))
            n += len(todo)
            if todo and not check:
                tmp = p.with_suffix(".tmp")
                shutil.copyfile(p, tmp)
                with open(tmp, "r+b") as f:
                    for at, r in todo:
                        f.seek(at)
                        f.write(r)
                os.replace(tmp, p)
        print(f"{t}: {n} textures {'need repair' if check else 'repaired'}", flush=True)


if __name__ == "__main__":
    main()
