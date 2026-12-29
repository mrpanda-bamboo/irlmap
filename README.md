<div align="center">

<img src="irlmap/web/static/logo.svg" width="96" alt="">

# irlmap

**Drive real Swiss roads in Assetto Corsa.**<br>
Pick a road or a whole town on the map, press build, and drive it.

[![Download](https://img.shields.io/badge/Download-irlmap.exe-0a84ff?style=for-the-badge)](https://github.com/mrpanda-bamboo/irlmap/releases/latest)

![Windows](https://img.shields.io/badge/Windows-10%2F11-blue) ![Assetto Corsa](https://img.shields.io/badge/Assetto%20Corsa-CSP-red) ![License](https://img.shields.io/badge/license-MIT-green)

<a href="https://github.com/mrpanda-bamboo/irlmap/releases/latest/download/irlmap.mp4"><img src="docs/images/drive.webp" width="100%" alt="Driving in Zürich and on the Klausen Pass, a comparison with a photo, and sun, rain, fog and snow in one drive, recorded in Assetto Corsa"></a>

[Watch in full quality](https://github.com/mrpanda-bamboo/irlmap/releases/latest/download/irlmap.mp4) (4K, 60 fps)

[Install](#install) · [Use](#use) · [What it builds](#what-it-builds) · [Development](#development) · [Data and licences](#data-and-licences)

</div>

irlmap downloads open Swiss map data, builds the terrain, roads, bridges, houses and trees from it, and writes a finished Assetto Corsa track. No 3D modelling, no track editor.

### Real life and in the game

![The Mittlere Brücke in Basel: photo and game](docs/images/compare_basel.jpg)

![A hairpin of the Klausen Pass: photo and game](docs/images/compare_klausen.jpg)

### On the road

| | |
| --- | --- |
| ![On the Hardbrücke in Zürich](docs/images/zurich.jpg) | ![Climbing the Klausen Pass](docs/images/pass.jpg) |
| ![The Hardbrücke over the railway, from above](docs/images/bridge.jpg) | ![The hairpins of the Klausen Pass from a drone](docs/images/drone.jpg) |
| ![A street in Bern](docs/images/bern.jpg) | ![Traffic on the Hardbrücke](docs/images/traffic.jpg) |

Sun, rain, fog and snow, on the same bridge:

![The same drive in sun, rain, fog and snow](docs/images/weather.jpg)

### From the map to the track

| Pick a place | Drive it |
| --- | --- |
| ![Map with a road selected](docs/images/create.jpg) | ![Library with the finished track](docs/images/library.jpg) |

## What it builds

- **Terrain** from swissALTI3D (0.5 m grid) with SWISSIMAGE aerial photos (12.5 cm/px beside roads), and the mountains around it up to 15 km away.
- **Roads** from OpenStreetMap, with widths from the Swiss cadastral survey: camber, banked curves, junctions, roundabouts, bridges, tunnels and Swiss road markings.
- **Buildings** from swissBUILDINGS3D and OpenStreetMap, with windows, doors and balconies.
- **Roadside:** guard rails, delineators, sidewalks, signs, traffic lights, street lamps, bus and tram stops, parking, railways with overhead lines, water and trees.
- **Driving:** ideal line (green: go, orange: corner ahead, red: brake), road traffic, start and finish arches, timer, speedometer with fuel level, free camera and car reset.
- **Petrol stations:** stop in a green bay at the pumps and the tank is full after 15 seconds.
- **Solid objects:** houses, walls, roofs and bridges are closed on every side, also underneath.
- Every build checks its own roads for bumps, gaps, steps and anything standing in a lane.

## Requirements

- Windows 10 or 11
- Assetto Corsa on Steam, with [Custom Shaders Patch](https://acstuff.club/patch/) for the in-game apps
- About 16 GB of free RAM for a city area; tracks take 0.5 to 1.5 GB of disk space each
- An internet connection for the first build of an area (downloads are cached)

## Install

1. Download `irlmap.exe` from the [latest release](https://github.com/mrpanda-bamboo/irlmap/releases/latest) and put it in a folder of its own. It keeps its downloads and settings there.
2. Start it. Windows SmartScreen may warn, because the file is not signed: choose **More info**, then **Run anyway**.
3. Build your first track. A short road takes a few minutes, a city area 10 to 20.

### From source

You need Python 3.11 or newer.

```
py -m pip install -r requirements.txt
py -m irlmap
```

`start-dev.bat` does both. `build-exe.bat` creates a single `irlmap.exe` that needs no Python. The speed-up library `irlmap/irlmap_native.dll` is included; `build-native.bat` rebuilds it with Rust. Without it, irlmap uses slower Python code.

## Use

1. Choose **Road** (start, destination, optional stops) or **Area** (a square of 1 to 4 km).
2. Search for a place, click on the map, or let **Suggest roads** find a winding road.
3. Check the **3D preview**, then press **Build track**. Builds can be paused, cancelled and edited.
4. Pick the track, a car, the time and the weather in the **Library** and press **Drive**.
5. **Start & finish** moves the two arches. In an area it also creates your course: the ideal line then runs exactly between them.

Steam has to be running and signed in. Before irlmap changes one of Assetto Corsa's main settings files (`race.ini`, `video.ini`, `controls.ini`), it saves a copy as `*.irlmap-backup`. It also turns off pit crews in practice sessions, through Custom Shaders Patch.

| Key | In the game |
| --- | --- |
| **F** | Free camera |
| **T** / **Y** | Stopwatch start and stop / reset |
| **R** | Put the car back on the road |

## Command line

```
py -m irlmap route "Altdorf UR" "Klausenpass" --corridor 250
py -m irlmap area  "Glarus" --size 2048
py -m irlmap drive irl_klausenpass --car ks_toyota_gt86
```

## Development

```
py -m pip install -r tests/requirements-test.txt
py -m pytest tests -q
py tools/rebuild_request.py tools/glarus_netstal.json    # build a saved request
py tools/track_sim.py irl_glarus_netstal                 # virtual car: holes, steps, walls, score 0-100
```

`irlmap/scene` creates the geometry, `irlmap/sources` downloads the map data, `irlmap/export` writes the track and `irlmap/web` is the launcher. The in-game Lua apps are in `irlmap/acapp`. Comments in the code name the places where a problem was first seen.

## Limits

- Switzerland only. Routes up to 30 km, areas up to 4 x 4 km.
- Details are only as good as the map data. Heights and widths are smoothed for driving, so this is not a survey.

## Data and licences

The code is under the [MIT licence](LICENSE). Tracks you build contain data with terms of their own; name these sources if you share a track:

- Terrain, aerial photos and buildings: © swisstopo
- Land cover: official Swiss cadastral survey, through geodienste.ch (terms differ by canton)
- Roads and objects: © OpenStreetMap contributors, ODbL
- Distant terrain: Mapzen Terrain Tiles on AWS Open Data

The photos in the comparisons, both cropped: Basel by Norbert Aepli ([Wikimedia Commons](https://commons.wikimedia.org/wiki/File:2015-10-04_Basel_0211.JPG), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) and the Klausen Pass by Julian Peter ([Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Klausenpass.jpg), [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)).

Some road and rock textures are read from your own Assetto Corsa installation and end up in the finished track. They belong to Kunos Simulazioni, so **do not publish built tracks that contain them**.

irlmap is a fan project and is not connected to Kunos Simulazioni, swisstopo or OpenStreetMap.
