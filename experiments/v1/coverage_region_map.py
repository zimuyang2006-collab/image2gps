"""All own photos (dataset_all3/photos.csv) on a street map with the course test region (Figure 1 of the project PDF:
streets 34th, Walnut, 33rd, Spruce; outline traced approximately on the street centre lines).
Output: report_materials/results/coverage_region_map.html (street map shows footways; satellite layer switchable).
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe coverage_region_map.py
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent; RES = ROOT / "report_materials" / "results"
# approximate outline of Figure 1 (lat, lon), clockwise from 34th & Walnut
REGION = [[39.95285, -75.19218], [39.95262, -75.18990], [39.95195, -75.19002], [39.95035, -75.19148], [39.95045, -75.19268]]

HTML = """<!doctype html><html><head><meta charset="utf-8"><title>Coverage vs test region</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>html,body,#map{height:100%;margin:0}.lg{background:#fff;padding:6px 9px;font:13px sans-serif;line-height:1.6;border-radius:4px}</style>
</head><body><div id="map"></div><script>
const D = __DATA__;
const osm = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {maxZoom: 21, maxNativeZoom: 19, attribution: '&copy; OpenStreetMap'});
const sat = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
  {maxZoom: 21, maxNativeZoom: 19, attribution: 'Imagery &copy; Esri'});
const map = L.map('map', {layers: [osm]}).setView([39.95165, -75.19125], 18);
L.polygon(D.region, {color: '#e8341c', weight: 3, fill: false}).addTo(map);
const col = {0: '#1f77d4', 1: '#e3b000', 2: '#19a34a'};
const lay = {0: L.layerGroup().addTo(map), 1: L.layerGroup().addTo(map), 2: L.layerGroup().addTo(map)};
for (const p of D.p) L.circleMarker([p[0], p[1]], {radius: 3.5, color: '#000', weight: 0.6, fillColor: col[p[2]], fillOpacity: 0.95}).addTo(lay[p[2]]);
L.control.layers({'Street map (footways)': osm, 'Satellite': sat},
  {'11-21..24 photos': lay[0], '11-30 photos': lay[1], '12-01 photos': lay[2]}).addTo(map);
const lg = L.control({position: 'bottomleft'});
lg.onAdd = () => { const d = L.DomUtil.create('div', 'lg'); d.innerHTML =
  '<span style="color:#1f77d4">&#9679;</span> 11-21..24 &nbsp; <span style="color:#e3b000">&#9679;</span> 11-30 &nbsp; ' +
  '<span style="color:#19a34a">&#9679;</span> 12-01 &nbsp; <span style="color:#e8341c">&#9473;</span> test region (approx.)'; return d; };
lg.addTo(map); L.control.scale({imperial: false}).addTo(map);
</script></body></html>"""


def main():
    ph = pd.read_csv(ROOT / "dataset_all3" / "photos.csv")
    data = dict(region=REGION, p=[[round(a, 7), round(b, 7), int(n)] for a, b, n in zip(ph.lat, ph.lon, ph.new)])
    (RES / "coverage_region_map.html").write_text(HTML.replace("__DATA__", json.dumps(data)), encoding="utf-8")
    print("written coverage_region_map.html,", len(ph), "photos (raw GPS)")


if __name__ == "__main__":
    main()
