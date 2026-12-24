"""Shoot only some photo spots of a track: py tools/shoot.py <track> <name prefix[,prefix..]> [tag]
(spots whose names start with the prefix, e.g. c for the round-C spots; photos in cache/shots/<track>/<tag>)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import tour  # noqa: E402
from irlmap import ac  # noqa: E402

if __name__ == "__main__":
    track, prefix = sys.argv[1], sys.argv[2]
    tag = sys.argv[3] if len(sys.argv) > 3 else prefix
    f = ac.tracks_dir() / track / "irlmap_shots.json"
    full = f.read_text(encoding="utf-8")
    shots = [s for s in json.loads(full) if s["name"].startswith(tuple(prefix.split(",")))]
    f.write_text(json.dumps(shots, indent=1), encoding="utf-8")
    try:
        tour.shoot(track, tag=tag)
    finally:
        f.write_text(full, encoding="utf-8")
