"""Add the 12-01 re-shoot to a NEW database dataset_all3/ (same rules as v1/add_new_photos.py, which made dataset_all2):
  - HEIC files in dataset/images not yet in dataset_all2 -> EXIF orientation -> long edge 512 -> JPEG 90, no EXIF (new files)
  - every dataset_all2 row (1277) keeps its label; the new photos are grouped only among themselves
    (connected components within 2.5 m, label = group median)
Outputs: dataset_all3/train.csv (dataset_all2 rows first, same order, then the new ones), dataset_all3/photos.csv.
Usage (from v1, PYTHONPATH=../heif_env/lib):  ..\\.venv5190\\Scripts\\python.exe add_new_photos_v8.py
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pillow_heif
from PIL import Image, ImageOps

pillow_heif.register_heif_opener()
ROOT = Path(__file__).resolve().parent.parent; IMG = ROOT / "dataset" / "images"
BASE, OUT = ROOT / "dataset_all2", ROOT / "dataset_all3"
R, LINK = 6371000.0, 2.5


def dms(v, ref):
    d = float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
    return -d if ref in ("S", "W") else d


def main():
    assert not OUT.exists(), f"{OUT} exists - not overwriting"
    base = pd.read_csv(BASE / "photos.csv")
    known = {Path(f).name for f in base.file_name}
    heics = sorted(p for p in IMG.glob("*.HEIC") if p.with_suffix(".jpg").name not in known)
    rows = []
    for k, p in enumerate(heics):
        im = Image.open(p); ex = im.getexif(); g = ex.get_ifd(0x8825); e = ex.get_ifd(0x8769)
        la, lo = dms(g[2], g[1]), dms(g[4], g[3])
        jp = p.with_suffix(".jpg")
        if not jp.exists():
            im = ImageOps.exif_transpose(im).convert("RGB"); s = 512 / max(im.size)
            im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS).save(jp, "JPEG", quality=90)
        rows.append(dict(file_name=f"../dataset/images/{jp.name}", lat=la, lon=lo, new=2,
                         hacc=float(g.get(31, np.nan)), dir=float(g.get(17, np.nan)), time=e.get(0x9003), f35=e.get(0xA405)))
        print(f"  converted {k + 1}/{len(heics)}", end="\r")
    print()
    nw = pd.DataFrame(rows)
    c0 = math.cos(math.radians(nw.lat.mean()))
    xy = np.stack([R * np.radians(nw.lon) * c0, R * np.radians(nw.lat)], 1)
    D = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    lab = -np.ones(len(nw), int); n = 0
    for i in range(len(nw)):
        if lab[i] >= 0:
            continue
        stack = [i]; lab[i] = n
        while stack:
            j = stack.pop()
            for k in np.where((D[j] <= LINK) & (lab < 0))[0]:
                lab[k] = n; stack.append(k)
        n += 1
    nw["station"] = lab + int(base.station.max()) + 1
    med = nw.groupby("station")[["lat", "lon"]].median()
    nw["Latitude"] = med.loc[nw.station, "lat"].values; nw["Longitude"] = med.loc[nw.station, "lon"].values
    span = max(D[np.ix_(lab == s, lab == s)].max() for s in range(n))
    allp = pd.concat([base, nw], ignore_index=True)
    OUT.mkdir()
    allp[["file_name", "Latitude", "Longitude"]].to_csv(OUT / "train.csv", index=False)
    allp.to_csv(OUT / "photos.csv", index=False)
    bxy = np.stack([R * np.radians(base.Longitude) * c0, R * np.radians(base.Latitude)], 1)
    nxy = np.stack([R * np.radians(nw.Longitude) * c0, R * np.radians(nw.Latitude)], 1)
    near = np.linalg.norm(nxy[:, None] - bxy[None], axis=-1).min(1)
    print(f"{len(allp)} photos ({len(nw)} new in {n} new groups, max span {span:.1f} m); new photo -> nearest earlier photo: "
          f"median {np.median(near):.1f} m, {int((near > 5).sum())} photos > 5 m, {int((near > 10).sum())} > 10 m")


if __name__ == "__main__":
    main()
