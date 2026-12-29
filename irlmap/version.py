"""Version of the launcher and of the track generator, and what changed.

VERSION is the app (launcher + generator code). GENERATOR is bumped whenever a rebuild gives a
better track: tracks remember the generator that built them, and the library offers a rebuild for
older ones."""

VERSION = "1.0.0"
GENERATOR = 34

CHANGELOG = [
    {"version": "1.0.0", "generator": 34, "date": "2026-12-29", "title": "First release",
     "items": ["Real Swiss roads and whole towns as Assetto Corsa tracks: pick a start and a finish, or a square on the map",
               "Terrain, roads, bridges, tunnels, houses, railways, water and trees from open Swiss map data",
               "3D preview, road suggestions, and builds that can be paused, cancelled and edited",
               "Traffic, ideal line, start and finish arches, timer, speedometer, free camera and car reset",
               "Sun, rain, fog and snow; petrol stations that fill the tank",
               "Every build checks its roads for bumps, gaps, steps and anything standing in a lane"]},
]
