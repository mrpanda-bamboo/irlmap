"""Photos of the same places in every weather: py tools/weathershots.py <track> [weather,weather] [spot,spot]
(starts the game once per weather, minimised and muted; pictures in cache/shots/<track>/w_<weather>)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tour                                 # noqa: E402
from irlmap import ac, weather              # noqa: E402

if __name__ == "__main__":
    ac.QUIET = True
    track = sys.argv[1]
    kinds = sys.argv[2].split(",") if len(sys.argv) > 2 else list(weather.KINDS)
    spots = sys.argv[3].split(",") if len(sys.argv) > 3 else ["03"]
    for k in kinds:
        tour.shoot(track, only=spots, tag=f"w_{k}", weather=k, timeout=240)
    print("done")
