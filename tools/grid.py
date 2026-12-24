"""Photos of a shoot as 2 x 2 contact sheets with their names: py tools/grid.py <photo folder> [w=960]"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw

if __name__ == "__main__":
    d = Path(sys.argv[1])
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 960
    h = w * 9 // 16
    fs = sorted(p for p in d.glob("*.jpg") if not p.name.startswith("grid_"))
    for k in range(0, len(fs), 4):
        page = Image.new("RGB", (2 * w, 2 * h), (20, 20, 20))
        for i, f in enumerate(fs[k:k + 4]):
            im = Image.open(f).convert("RGB").resize((w, h))
            ImageDraw.Draw(im).text((10, 8), f.stem, fill=(255, 255, 0))
            page.paste(im, ((i % 2) * w, (i // 2) * h))
        out = d / f"grid_{k // 4:02d}.jpg"
        page.save(out, quality=88)
        print(out)
