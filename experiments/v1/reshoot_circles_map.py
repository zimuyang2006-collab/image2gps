"""Put the re-shooting circles (report_materials/results/reshoot_circles.csv) on a real map.
Outputs (report_materials/results/):
  reshoot_map_circles.html : open in a browser; Leaflet + OpenStreetMap / satellite tiles (loaded by the browser)
  reshoot_circles.kml      : import into Google My Maps / Google Earth on the phone
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe reshoot_circles_map.py
"""
import json, math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / "report_materials" / "results"

HTML = """<!doctype html><html><head><meta charset="utf-8"><title>Re-shooting circles</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>html,body,#map{height:100%;margin:0}</style></head><body><div id="map"></div><script>
const areas = __AREAS__;
const osm = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',
  {maxZoom: 20, maxNativeZoom: 19, attribution: '&copy; OpenStreetMap contributors'});
const sat = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
  {maxZoom: 20, maxNativeZoom: 19, attribution: 'Imagery &copy; Esri'});
const map = L.map('map', {layers: [sat]}).setView([areas[0].latitude, areas[0].longitude], 18);
L.control.layers({'Satellite': sat, 'Street map': osm}).addTo(map);
const g = L.featureGroup().addTo(map);
for (const a of areas) {
  L.circle([a.latitude, a.longitude], {radius: a.radius_m, color: '#ff2020', weight: 4, fillOpacity: 0.15})
    .bindPopup(`<b>${a.area}</b> (${a.n_samples} sample photo(s))<br>${a.latitude}, ${a.longitude}<br>radius ${a.radius_m} m`)
    .addTo(g);
  L.marker([a.latitude, a.longitude], {icon: L.divIcon({className: '', html:
    `<div style="font:bold 28px sans-serif;color:#fff;text-shadow:0 0 4px #000">${a.area}</div>`})}).addTo(g);
}
map.fitBounds(g.getBounds().pad(0.25));
L.control.scale({imperial: false}).addTo(map);
</script></body></html>"""


def ring(lat, lon, r, n=72):
    c = math.cos(math.radians(lat)); pts = []
    for k in range(n + 1):
        t = 2 * math.pi * k / n
        pts.append(f"{lon + math.degrees(r * math.sin(t) / (6371000 * c)):.7f},"
                   f"{lat + math.degrees(r * math.cos(t) / 6371000):.7f},0")
    return " ".join(pts)


def main():
    df = pd.read_csv(OUT / "reshoot_circles.csv")
    areas = df[["area", "n_samples", "latitude", "longitude", "radius_m"]].to_dict("records")
    (OUT / "reshoot_map_circles.html").write_text(HTML.replace("__AREAS__", json.dumps(areas)), encoding="utf-8")
    pm = "".join(
        f"<Placemark><name>{a['area']}</name><description>{a['n_samples']} sample photo(s), radius {a['radius_m']} m"
        f"</description><styleUrl>#red</styleUrl><Polygon><outerBoundaryIs><LinearRing><coordinates>"
        f"{ring(a['latitude'], a['longitude'], a['radius_m'])}</coordinates></LinearRing></outerBoundaryIs></Polygon></Placemark>"
        f"<Placemark><name>{a['area']} center</name><Point><coordinates>{a['longitude']},{a['latitude']},0"
        f"</coordinates></Point></Placemark>" for a in areas)
    kml = ('<?xml version="1.0" encoding="UTF-8"?><kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
           '<name>Re-shooting circles</name><Style id="red"><LineStyle><color>ff2020ff</color><width>4</width></LineStyle>'
           '<PolyStyle><color>402020ff</color></PolyStyle></Style>' + pm + '</Document></kml>')
    (OUT / "reshoot_circles.kml").write_text(kml, encoding="utf-8")
    print("wrote reshoot_map_circles.html, reshoot_circles.kml")


if __name__ == "__main__":
    main()
