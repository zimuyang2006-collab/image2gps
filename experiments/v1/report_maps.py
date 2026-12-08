"""Basemaps for the report / slides, rendered by headless Edge from small Leaflet pages (map tiles: OpenStreetMap, greyscale, opaque).
  report/figures/src/map_coverage.png : every own photo coloured by shooting session, the 28 removed GPS-drift photos, test region
  report/figures/src/map_station.png  : street-map close-up of the example station (IMG_2913..2920), centred on it
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe report_maps.py
"""
import json, subprocess, time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "report" / "figures" / "src"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
REGION = [[39.95285, -75.19218], [39.95262, -75.18990], [39.95195, -75.19002], [39.95035, -75.19148], [39.95045, -75.19268]]
STATION_FIRST = 2913                     # example station: IMG_2913 .. IMG_2920 (8 shots)

HEAD = """<!doctype html><html><head><meta charset="utf-8">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>html,body,#map{height:100%;margin:0;background:#fff}.leaflet-control-scale-line{font:15px Arial;border-width:2px}
.leaflet-control-attribution{font:11px Arial}.leaflet-tile-pane{filter:grayscale(100%) contrast(0.5) brightness(1.32)}</style></head><body><div id="map"></div><script>"""

COVER = HEAD + """
const D = __DATA__;
const map = L.map('map', {zoomControl: false, zoomSnap: 0.1});
L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',
  {maxZoom: 21, maxNativeZoom: 19, attribution: '&copy; OpenStreetMap contributors'}).addTo(map);
map.fitBounds(D.region, {padding: [30, 30]});
L.polygon(D.region, {color: '#222', weight: 2.5, dashArray: '8 6', fill: false}).addTo(map);
const col = ['#3b6fb6', '#e08a1e', '#2a9d5c'];
for (const p of D.p) L.circleMarker([p[0], p[1]], {radius: 4.2, color: '#ffffff', weight: 0.8, fillColor: col[p[2]], fillOpacity: 1}).addTo(map);
for (const p of D.drop) L.circleMarker([p[0], p[1]], {radius: 6.5, color: '#d62728', weight: 2.2, fill: false}).addTo(map);
L.circleMarker(D.st, {radius: 11, color: '#111', weight: 3, fill: false}).addTo(map);
L.control.scale({imperial: false, position: 'bottomleft', maxWidth: 160}).addTo(map);
</script></body></html>"""

STATION = HEAD + """
const D = __DATA__;
const map = L.map('map', {zoomControl: false, zoomSnap: 0.1}).setView(D.st, 18.6);
L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',
  {maxZoom: 21, maxNativeZoom: 19, attribution: '&copy; OpenStreetMap contributors'}).addTo(map);
L.circleMarker(D.st, {radius: 9, color: '#fff', weight: 2.5, fillColor: '#d62728', fillOpacity: 1}).addTo(map);
L.control.scale({imperial: false, position: 'bottomleft', maxWidth: 140}).addTo(map);
</script></body></html>"""


def shoot(html: Path, png: Path, w: int, h: int) -> None:
    subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--window-size={w},{h}",
                    "--virtual-time-budget=20000", f"--screenshot={png}", html.as_uri()], check=True, timeout=120)
    for _ in range(60):
        if png.exists():
            return
        time.sleep(1)


def main():
    SRC.mkdir(parents=True, exist_ok=True)
    ph = pd.read_csv(ROOT / "dataset_all3" / "photos.csv")
    chk = pd.read_csv(ROOT / "report_materials" / "results" / "check_new_labels.csv")
    dropped = set(chk.file_name[chk["drop"].astype(bool)].map(lambda f: Path(f).name))
    ph["name"] = ph.file_name.map(lambda f: Path(f).name)
    keep, drop = ph[~ph.name.isin(dropped)], ph[ph.name.isin(dropped)]
    st = ph[ph.name.isin([f"IMG_{STATION_FIRST + k}.jpg" for k in range(8)])]
    assert len(st) == 8 and len(drop) == 28, (len(st), len(drop))
    stc = [round(st.lat.mean(), 7), round(st.lon.mean(), 7)]
    data = dict(region=REGION, st=stc,
                p=[[round(a, 7), round(b, 7), int(n)] for a, b, n in zip(keep.lat, keep.lon, keep.new)],
                drop=[[round(a, 7), round(b, 7)] for a, b in zip(drop.lat, drop.lon)])
    (SRC / "map_coverage.html").write_text(COVER.replace("__DATA__", json.dumps(data)), encoding="utf-8")
    (SRC / "map_station.html").write_text(STATION.replace("__DATA__", json.dumps(dict(st=stc))), encoding="utf-8")
    shoot(SRC / "map_coverage.html", SRC / "map_coverage.png", 1300, 1400)
    shoot(SRC / "map_station.html", SRC / "map_station.png", 900, 900)
    print("kept", len(keep), "dropped", len(drop), "station", stc)


if __name__ == "__main__":
    main()
