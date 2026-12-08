"""Re-shooting map: which viewing directions are missing at each shooting station.
Headings come from the HEIC originals (EXIF GPSImgDirection, magnetic; Philadelphia declination about -11.6 deg is
applied to get true north). Stations = photos within 2.5 m (single linkage). 'Along-path' directions of a station =
bearings to neighbouring stations 4-15 m away (where one can walk). A direction is MISSING if no photo of the station
points within +-30 deg of it.
Outputs: report_materials/results/reshoot_map.png  (blue ticks = existing photo headings, red arrows = missing
         along-path directions, red x = course samples), report_materials/results/reshoot_list.csv, v1/coverage_directions_out.txt
Usage (from v1, PYTHONPATH=../heif_env/lib):  ..\\.venv5190\\Scripts\\python.exe coverage_directions.py
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pillow_heif
from PIL import Image, ImageDraw

pillow_heif.register_heif_opener()
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
OUT = ROOT / "report_materials" / "results"
DECL, R = -11.6, 6371000.0


def main():
    db = pd.read_csv(ROOT / "dataset_all" / "train.csv"); sa = pd.read_csv(ROOT / "5190 final template" / "train" / "metadata.csv")
    lat0, lon0 = db.Latitude.mean(), db.Longitude.mean()
    xy = lambda la, lo: np.stack([R * np.radians(np.asarray(lo) - lon0) * math.cos(math.radians(lat0)),
                                  R * np.radians(np.asarray(la) - lat0)], -1)
    P = xy(db.Latitude, db.Longitude); Q = xy(sa.Latitude, sa.Longitude)
    head = np.full(len(db), np.nan)
    for i, f in enumerate(db.file_name):
        p = ROOT / "images_raw" / (Path(f).stem + ".HEIC")
        if p.exists():
            g = Image.open(p).getexif().get_ifd(0x8825)
            if 17 in g:
                h = float(g[17]) + (DECL if str(g.get(16, "M")).upper().startswith("M") else 0.0)
                head[i] = h % 360
    # stations: single linkage within 2.5 m
    lab = -np.ones(len(db), int); n = 0
    D = np.linalg.norm(P[:, None] - P[None], axis=-1)
    for i in range(len(db)):
        if lab[i] >= 0:
            continue
        stack = [i]; lab[i] = n
        while stack:
            j = stack.pop()
            for k in np.where((D[j] <= 2.5) & (lab < 0))[0]:
                lab[k] = n; stack.append(k)
        n += 1
    S = np.array([P[lab == s].mean(0) for s in range(n)])
    rows, missing_total, along_total = [], 0, 0
    bearing = lambda v: (math.degrees(math.atan2(v[0], v[1])) + 360) % 360      # 0 = north, clockwise
    adiff = lambda a, b: abs((a - b + 180) % 360 - 180)
    miss_arrows = []
    for s in range(n):
        hs = head[lab == s]; hs = hs[~np.isnan(hs)]
        dS = np.linalg.norm(S - S[s], axis=1); nb = np.where((dS >= 4) & (dS <= 15))[0]
        dirs = []
        for j in nb:
            b = bearing(S[j] - S[s])
            if all(adiff(b, d) > 30 for d in dirs):
                dirs.append(b)
        miss = [b for b in dirs if len(hs) == 0 or min(adiff(b, h) for h in hs) > 30]
        along_total += len(dirs); missing_total += len(miss)
        for b in miss:
            miss_arrows.append((s, b))
        la = lat0 + math.degrees(S[s, 1] / R); lo = lon0 + math.degrees(S[s, 0] / (R * math.cos(math.radians(lat0))))
        rows.append(dict(station=s, latitude=round(la, 7), longitude=round(lo, 7), photos=int((lab == s).sum()),
                         headings_deg=" ".join(f"{h:.0f}" for h in sorted(hs)),
                         along_path_dirs_deg=" ".join(f"{b:.0f}" for b in dirs),
                         MISSING_dirs_deg=" ".join(f"{b:.0f}" for b in miss)))
    pd.DataFrame(rows).to_csv(OUT / "reshoot_list.csv", index=False)

    lo_, hi_ = np.minimum(P.min(0), Q.min(0)) - 15, np.maximum(P.max(0), Q.max(0)) + 15
    Sc = 4; W, H = int((hi_ - lo_)[0] * Sc), int((hi_ - lo_)[1] * Sc)
    im = Image.new("RGB", (W, H + 40), "white"); d = ImageDraw.Draw(im)
    px = lambda p: ((p[0] - lo_[0]) * Sc, (hi_[1] - p[1]) * Sc + 40)
    for i in range(len(db)):
        if not np.isnan(head[i]):
            x, y = px(S[lab[i]]); a = math.radians(head[i])
            d.line([x, y, x + 14 * math.sin(a), y - 14 * math.cos(a)], fill=(60, 110, 220), width=2)
    for s, b in miss_arrows:
        x, y = px(S[s]); a = math.radians(b); x2, y2 = x + 26 * math.sin(a), y - 26 * math.cos(a)
        d.line([x, y, x2, y2], fill=(220, 40, 40), width=3)
        for da in (2.6, -2.6):
            d.line([x2, y2, x2 - 8 * math.sin(a + da / 4 * math.pi / 2.6 * 0.6), y2 + 8 * math.cos(a + da / 4 * math.pi / 2.6 * 0.6)],
                   fill=(220, 40, 40), width=3)
    for s in range(n):
        x, y = px(S[s]); d.ellipse([x - 3, y - 3, x + 3, y + 3], fill="black")
    for q in Q:
        x, y = px(q); d.line([x - 9, y - 9, x + 9, y + 9], fill=(200, 0, 0), width=4); d.line([x - 9, y + 9, x + 9, y - 9], fill=(200, 0, 0), width=4)
    d.text((6, 4), "black dot = station, blue = existing photo heading, red arrow = MISSING along-path direction, "
                   "red x = course sample; north up, 4 px per metre", fill="black")
    im.save(OUT / "reshoot_map.png")
    ok = ~np.isnan(head)
    txt = (f"photos with a heading: {ok.sum()}/{len(db)}; stations: {n}; photos per station: {len(db) / n:.1f}\n"
           f"along-path directions: {along_total}, missing (no photo within 30 deg): {missing_total} "
           f"({missing_total / max(along_total, 1):.0%}); stations with at least one missing: "
           f"{sum(1 for r in rows if r['MISSING_dirs_deg'])}/{n}")
    print(txt); (HERE / "coverage_directions_out.txt").write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
