# irlmap Tests

Offline-Testsuite (kein Internet, keine AC-Installation nötig). Läuft in ca. 10 s.

```
py -m pip install -r tests/requirements-test.txt
py -m pytest tests -q
```

| Datei | Prüft |
|---|---|
| `test_geo.py` | LV95/WGS84, lokaler Rahmen (Massstab), Kacheln, Korridor |
| `test_roads.py` | OSM-Tags → Breite/Spuren/Belag, Mittellinie, Kurvenradien, Haarnadeln, Höhenprofil |
| `test_junctions.py` | T-Kreuzung, Kreuzung, Gabelung, Kreisel am Hang: Strassenprüfung meldet keine Stufen |
| `test_export.py` | KN5 schreiben/lesen, Achsen, Spawn, surfaces.ini, DDS, Markierungsmasse, KI-Linie |
| `test_app.py` | Launcher-API: Einstellungen, Build-Warteschlange (Pause/Abbruch/Fehler), Datei-Endpunkte, JS-Syntax |
| `test_ingame_apps.py` | CSP-Lua-Apps kompilieren (LuaJIT), Manifeste, Hotkeys F/T/Y |
| `test_misc.py` | AC-ini-Bearbeitung, A*-Routing, OSM-Parser, Triangulierung, Changelog, Rust = numpy |

Tests mit `xfail` dokumentieren bekannte Lücken (z. B. KI ignoriert `maxspeed`). Sobald eine
Lücke behoben ist, schlägt der Test als XPASS fehl: dann `xfail` entfernen.

## Fertige Strecke prüfen (nur lesen)

```
py tests/track_audit.py "<AC>\content\tracks\irl_glarus_netstal" --steps --json audit.json
```

Prüft Datendateien, KN5-Struktur (16-Bit-Grenzen, NaN, kaputte/umgedrehte Dreiecke), Texturen,
KI-Linie (Format, Höhe auf der Fahrbahn, Lage, Tempo) und mit `--steps` die Stufenprüfung von
`tools/surface_check.py` auf der Strassen-KN5.
