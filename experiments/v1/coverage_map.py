"""Map of where our 1080 own photos were taken vs the 10 course samples, plus density numbers.
Output: report_materials/results/coverage_map.png and coverage_map_out.txt
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe coverage_map.py
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
OUT = ROOT / "report_materials" / "results"
db = pd.read_csv(ROOT / "dataset_all" / "train.csv"); sa = pd.read_csv(ROOT / "5190 final template" / "train" / "metadata.csv")
lat0, lon0 = db.Latitude.mean(), db.Longitude.mean()
xy = lambda la, lo: np.stack([6371000 * np.radians(np.asarray(lo) - lon0) * math.cos(math.radians(lat0)),
                              6371000 * np.radians(np.asarray(la) - lat0)], -1)
P, Q = xy(db.Latitude, db.Longitude), xy(sa.Latitude, sa.Longitude)

# stations = photos within 1 m of each other
st = []
for p in P:
    if not any(np.linalg.norm(p - s) < 1.0 for s in st):
        st.append(p)
st = np.array(st)
nn = np.sort(np.linalg.norm(st[:, None] - st[None], axis=-1), 1)[:, 1]
lo_, hi_ = np.minimum(P.min(0), Q.min(0)) - 15, np.maximum(P.max(0), Q.max(0)) + 15
span = hi_ - lo_
# area that is within 10 m of a station, on a 2 m grid inside the bounding box
gx, gy = np.meshgrid(np.arange(lo_[0], hi_[0], 2), np.arange(lo_[1], hi_[1], 2))
G = np.stack([gx.ravel(), gy.ravel()], 1)
dmin = np.min(np.linalg.norm(G[:, None] - st[None], axis=-1), 1)

L = [f"own photos: {len(P)} at {len(st)} shooting stations (photos within 1 m grouped)",
     f"photos per station: {len(P) / len(st):.1f}",
     f"distance from a station to the nearest other station: median {np.median(nn):.1f} m, p90 {np.percentile(nn, 90):.1f} m,"
     f" max {nn.max():.1f} m",
     f"covered box: {span[0]:.0f} m (east-west) x {span[1]:.0f} m (north-south)",
     f"share of the box within 5 m of a station: {(dmin <= 5).mean():.0%}, within 10 m: {(dmin <= 10).mean():.0%},"
     f" farther than 20 m: {(dmin > 20).mean():.0%}",
     "", "10 course samples: distance to the nearest station"]
for f, q in zip(sa.file_name, Q):
    L.append(f"  {f:13s} {np.min(np.linalg.norm(st - q, axis=1)):5.1f} m")
txt = "\n".join(L); print(txt)
(OUT / "coverage_map_out.txt").write_text(txt + "\n", encoding="utf-8")

S = 4                                                         # pixels per metre
W, H = int(span[0] * S), int(span[1] * S)
im = Image.new("RGB", (W, H + 40), "white"); d = ImageDraw.Draw(im)
px = lambda p: ((p[0] - lo_[0]) * S, (hi_[1] - p[1]) * S + 40)
for s in st:                                                  # 10 m reach of each station
    x, y = px(s); d.ellipse([x - 10 * S, y - 10 * S, x + 10 * S, y + 10 * S], fill=(220, 235, 250))
for p in P:
    x, y = px(p); d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(40, 90, 200))
for q in Q:
    x, y = px(q); d.line([x - 9, y - 9, x + 9, y + 9], fill=(220, 40, 40), width=4); d.line([x - 9, y + 9, x + 9, y - 9], fill=(220, 40, 40), width=4)
for m in range(0, int(span[0]), 50):                          # 50 m scale ticks
    d.line([m * S, 30, m * S, 40], fill="black"); d.text((m * S + 2, 18), f"{m} m", fill="black")
d.text((6, 2), "blue dots = our 1080 photos, light blue = within 10 m of a shooting station, red x = 10 course samples; north up",
       fill="black")
im.save(OUT / "coverage_map.png")
