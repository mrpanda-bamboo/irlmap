"""irlmap command line.

    py -m irlmap                      Launcher (Standard)
    py -m irlmap area  "Glarus" --size 2048
    py -m irlmap route "Altdorf UR" "Klausenpass" --corridor 250
    py -m irlmap drive <track_id> --car ks_mazda_mx5_cup
"""

from __future__ import annotations

import argparse
import sys

from . import ac
from .pipeline import BuildRequest, build_track


def _place(text):
    from .sources.geocode import search
    hits = search(text)
    if not hits:
        sys.exit(f"Place not found: {text}")
    print(f"  {text} → {hits[0]['label']} ({hits[0]['lat']:.5f}, {hits[0]['lon']:.5f})")
    return hits[0]["lat"], hits[0]["lon"]


def _bar(frac, label, _state={"last": ""}):
    line = f"\r  [{'█' * int(frac * 30):<30}] {frac * 100:5.1f}%  {label[:50]:<50}"
    if line != _state["last"]:
        sys.stdout.write(line)
        sys.stdout.flush()
        _state["last"] = line


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    ap = argparse.ArgumentParser(prog="irlmap", description="Real Swiss roads as Assetto Corsa tracks.")
    sub = ap.add_subparsers(dest="cmd")

    a = sub.add_parser("area", help="build an area around a place")
    a.add_argument("place")
    a.add_argument("--size", type=int, default=2048, help="side length in m (max. 4096)")
    a.add_argument("--name")

    r = sub.add_parser("route", help="build a road from A to B")
    r.add_argument("places", nargs="+", help="start, optional stops, destination")
    r.add_argument("--corridor", type=int, default=250, help="width left and right of the road in m")
    r.add_argument("--name")

    d = sub.add_parser("drive", help="drive a track in Assetto Corsa")
    d.add_argument("track")
    d.add_argument("--car", default="ks_mazda_mx5_cup")
    d.add_argument("--skin")

    s = sub.add_parser("serve", help="start the launcher")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--browser", action="store_true", help="in the normal browser instead of the app window")
    s.add_argument("--no-open", action="store_true", help="do not open a window")

    args = ap.parse_args(argv)
    log = lambda m: print("\n  " + m if not m.startswith(" ") else m)
    if args.cmd in (None, "serve"):
        from .web.app import serve
        serve(getattr(args, "port", 8765), app_window=not getattr(args, "browser", False),
              open_window=not getattr(args, "no_open", False))
    elif args.cmd == "area":
        lat, lon = _place(args.place)
        req = BuildRequest(args.name or args.place, "area", center=(lat, lon), size_m=args.size)
        track, _ = build_track(req, ac.tracks_dir(), log, _bar)
        print(f"\n  Done: {track.name}")
    elif args.cmd == "route":
        pts = [_place(p) for p in args.places]
        req = BuildRequest(args.name or f"{args.places[0]} – {args.places[-1]}", "route", waypoints=pts,
                           corridor_m=args.corridor)
        track, _ = build_track(req, ac.tracks_dir(), log, _bar)
        print(f"\n  Done: {track.name}")
    elif args.cmd == "drive":
        cars = {c["id"]: c for c in ac.cars()}
        if args.car not in cars:
            sys.exit(f"Car not found: {args.car}")
        skins = cars[args.car].get("skins") or [{"id": ""}]
        ac.launch(args.track, args.car, args.skin or skins[0]["id"])
        print("  Starting Assetto Corsa …")


if __name__ == "__main__":
    main()
