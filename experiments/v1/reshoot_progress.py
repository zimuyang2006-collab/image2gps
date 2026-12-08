"""Re-shooting progress against the earlier plan (report_materials/results/reshoot_plan_v2.csv + reshoot_circles.csv).
A planned stop counts as done when a photo of the 11-30 re-shoot (dataset_all2/photos.csv, new == 1) is within 4 m.
Outputs (report_materials/results/):
  reshoot_remaining_v2.csv   remaining stops, renumbered in walking order (priority 1 -> 2 -> 3)
  reshoot_progress_map.html  satellite map: red circles, old photos (blue), 11-30 photos (yellow), remaining stops (numbered)
  reshoot_remaining_v2.kml   remaining stops for Google My Maps on the phone
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe reshoot_progress.py
"""
import json, math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent; RES = ROOT / "report_materials" / "results"
R, DONE_M = 6371000.0, 4.0
COL = {1: "#ff2020", 2: "#ff9900", 3: "#ffe000"}

HTML = """<!doctype html><html><head><meta charset="utf-8"><title>Re-shooting progress</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>html,body,#map{height:100%;margin:0}.lg{background:#fff;padding:6px 9px;font:13px sans-serif;line-height:1.6;border-radius:4px}
.n{font:bold 11px sans-serif;color:#fff;text-shadow:0 0 3px #000,0 0 3px #000}</style></head><body><div id="map"></div><script>
const D = __DATA__;
const sat = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
  {maxZoom: 21, maxNativeZoom: 19, attribution: 'Imagery &copy; Esri'});
const osm = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {maxZoom: 21, maxNativeZoom: 19, attribution: '&copy; OpenStreetMap'});
const map = L.map('map', {layers: [sat]}).setView([D.circles[0].latitude, D.circles[0].longitude], 18);
const g = L.featureGroup().addTo(map), old = L.layerGroup().addTo(map), nw = L.layerGroup().addTo(map), todo = L.layerGroup().addTo(map);
for (const a of D.circles) L.circle([a.latitude, a.longitude], {radius: a.radius_m, color: '#ff2020', weight: 3, fillOpacity: 0.06}).addTo(g);
for (const p of D.old) L.circleMarker(p, {radius: 2.5, color: '#29b6ff', weight: 0, fillOpacity: 0.9}).addTo(old);
for (const p of D.new) L.circleMarker(p, {radius: 3.5, color: '#000', weight: 1, fillColor: '#ffeb3b', fillOpacity: 1}).addTo(nw);
for (const s of D.todo) {
  L.circleMarker([s.latitude, s.longitude], {radius: 7, color: s.col, weight: 3, fillOpacity: 0})
    .bindPopup(`<b>#${s.order}</b> (priority ${s.priority})<br>${s.latitude}, ${s.longitude}<br>${s.shoot}`).addTo(todo).addTo(g);
  L.marker([s.latitude, s.longitude], {icon: L.divIcon({className: 'n', iconAnchor: [-6, 14], html: String(s.order)})}).addTo(todo);
}
map.fitBounds(L.latLngBounds(D.todo.map(s => [s.latitude, s.longitude]).concat(D.old)).pad(0.03));
L.control.layers({'Satellite': sat, 'Street map': osm},
  {'old photos (11-21..24)': old, 'new photos (11-30)': nw, 'remaining stops': todo}).addTo(map);
const lg = L.control({position: 'bottomleft'});
lg.onAdd = () => { const d = L.DomUtil.create('div', 'lg'); d.innerHTML =
  '<span style="color:#29b6ff">&#9679;</span> old photos &nbsp; <span style="color:#d4b800">&#9679;</span> 11-30 photos<br>' +
  'remaining: <span style="color:#ff2020">&#9711;</span> P1 &nbsp;<span style="color:#ff9900">&#9711;</span> P2 &nbsp;' +
  '<span style="color:#d4b800">&#9711;</span> P3 &nbsp; (number = order, tap for details)'; return d; };
lg.addTo(map); L.control.scale({imperial: false}).addTo(map);
</script></body></html>"""


def main():
    ph = pd.read_csv(ROOT / "dataset_all2" / "photos.csv"); pl = pd.read_csv(RES / "reshoot_plan_v2.csv")
    ci = pd.read_csv(RES / "reshoot_circles.csv")
    c0 = math.cos(math.radians(ph.lat.mean()))
    xy = lambda la, lo: np.stack([R * np.radians(np.asarray(lo, float)) * c0, R * np.radians(np.asarray(la, float))], -1)
    new = ph[ph.new == 1]; N = xy(new.lat, new.lon)
    d = np.linalg.norm(xy(pl.latitude, pl.longitude)[:, None] - N[None], axis=-1).min(1)
    pl["done"] = d <= DONE_M
    P = xy(pl.latitude, pl.longitude); pl["in_circle"] = False
    for r in ci.itertuples():                                   # red circles are already dense: not re-shot
        pl.loc[np.linalg.norm(P - xy([r.latitude], [r.longitude])[0], axis=1) <= r.radius_m, "in_circle"] = True
    print(f"skipped: {int((~pl.done & pl.in_circle).sum())} remaining stops inside the red circles")
    todo = pl[~pl.done & ~pl.in_circle].copy(); todo["plan_order"] = todo.order; todo["order"] = range(1, len(todo) + 1)
    todo[["order", "priority", "where", "latitude", "longitude", "shoot", "plan_order"]].to_csv(
        RES / "reshoot_remaining_v2.csv", index=False)
    data = dict(circles=ci[["area", "latitude", "longitude", "radius_m"]].to_dict("records"),
                old=ph[ph.new == 0][["lat", "lon"]].round(7).values.tolist(), new=new[["lat", "lon"]].round(7).values.tolist(),
                todo=[dict(order=int(r.order), priority=int(r.priority), latitude=r.latitude, longitude=r.longitude,
                           shoot=r.shoot, col=COL[int(r.priority)]) for r in todo.itertuples()])
    (RES / "reshoot_progress_map.html").write_text(HTML.replace("__DATA__", json.dumps(data)), encoding="utf-8")
    pm = "".join(f"<Placemark><name>{r.order} (P{r.priority})</name><description>{r.shoot}</description>"
                 f"<Point><coordinates>{r.longitude},{r.latitude},0</coordinates></Point></Placemark>" for r in todo.itertuples())
    (RES / "reshoot_remaining_v2.kml").write_text('<?xml version="1.0" encoding="UTF-8"?><kml xmlns="http://www.opengis.net/kml/2.2">'
                                                 f"<Document><name>Remaining stops</name>{pm}</Document></kml>", encoding="utf-8")
    for p in (1, 2, 3):
        s = pl[pl.priority == p]; print(f"priority {p}: done {int(s.done.sum())}/{len(s)}")
    print(f"remaining {len(todo)} stops; new photos {len(new)}, of which within {DONE_M:.0f} m of a planned stop: "
          f"{int((np.linalg.norm(N[:, None] - xy(pl.latitude, pl.longitude)[None], axis=-1).min(1) <= DONE_M).sum())}")


if __name__ == "__main__":
    main()
