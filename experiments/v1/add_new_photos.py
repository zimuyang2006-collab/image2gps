"""Add the re-shot photos (HEIC files in dataset/images without a .jpg twin) to a NEW database dataset_all2/.
  1. HEIC -> EXIF orientation -> long edge 512 -> JPEG quality 90, no EXIF -> dataset/images/IMG_xxxx.jpg (new files only)
  2. raw GPS / heading / accuracy / time from the HEIC EXIF
  3. old photos keep their dataset_all labels unchanged; the new photos are grouped among themselves (connected
     components within 2.5 m, label = group median; same rule as dataset_all). Grouping old + new together chained
     stations (15 m spans, old labels moved up to 7.6 m), so it is not done.
Outputs: dataset_all2/train.csv (file_name, Latitude, Longitude; old 1080 rows first in the old order, then the new ones),
         dataset_all2/photos.csv (per photo: raw GPS, station, new flag, ...).  Nothing existing is modified.
Usage (from v1, PYTHONPATH=../heif_env/lib):  ..\\.venv5190\\Scripts\\python.exe add_new_photos.py
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pillow_heif
from PIL import Image, ImageOps

pillow_heif.register_heif_opener()
ROOT = Path(__file__).resolve().parent.parent; IMG = ROOT / "dataset" / "images"; OUT = ROOT / "dataset_all2"
R, LINK = 6371000.0, 2.5


def dms(v, ref):
    d = float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
    return -d if ref in ("S", "W") else d


def main():
    assert not OUT.exists(), f"{OUT} exists - not overwriting"
    old_db = pd.read_csv(ROOT / "dataset_all" / "train.csv")
    ap = pd.read_csv(ROOT / "dataset" / "all_photos.csv")
    ap = ap[ap.jpg.notna() & (ap.excluded.isna() | (ap.excluded == ""))]
    raw = {Path(j).name: (la, lo) for j, la, lo in zip(ap.jpg, ap.lat, ap.lon)}
    rows = []
    for f in old_db.file_name:
        la, lo = raw[Path(f).name]; rows.append(dict(file_name=f, lat=la, lon=lo, new=0))
    old_names = {Path(f).name for f in old_db.file_name}
    heics = sorted(p for p in IMG.glob("*.HEIC") if p.with_suffix(".jpg").name not in old_names)
    for k, p in enumerate(heics):
        im = Image.open(p); ex = im.getexif(); g = ex.get_ifd(0x8825); e = ex.get_ifd(0x8769)
        la, lo = dms(g[2], g[1]), dms(g[4], g[3])
        im = ImageOps.exif_transpose(im).convert("RGB"); s = 512 / max(im.size)
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
        jp = p.with_suffix(".jpg")
        if not jp.exists():
            im.save(jp, "JPEG", quality=90)
        rows.append(dict(file_name=f"../dataset/images/{jp.name}", lat=la, lon=lo, new=1,
                         hacc=float(g.get(31, np.nan)), dir=float(g.get(17, np.nan)), time=e.get(0x9003),
                         f35=e.get(0xA405)))
        print(f"  converted {k + 1}/{len(heics)}", end="\r")
    print()
    df = pd.DataFrame(rows)
    lat0 = df.lat.mean(); c0 = math.cos(math.radians(lat0))
    xy = np.stack([R * np.radians(df.lon) * c0, R * np.radians(df.lat)], 1)
    D = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    isnew = df.new.values == 1
    D[np.ix_(~isnew, isnew)] = np.inf; D[np.ix_(isnew, ~isnew)] = np.inf     # never link old and new photos
    D[np.ix_(~isnew, ~isnew)] = np.inf                                        # old photos: keep the old stations
    lab = -np.ones(len(df), int); n = 0
    for i in range(len(df)):
        if lab[i] >= 0:
            continue
        stack = [i]; lab[i] = n
        while stack:
            j = stack.pop()
            for k in np.where((D[j] <= LINK) & (lab < 0))[0]:
                lab[k] = n; stack.append(k)
        n += 1
    df["station"] = lab
    med = df.groupby("station")[["lat", "lon"]].median()
    df["Latitude"] = med.loc[lab, "lat"].values; df["Longitude"] = med.loc[lab, "lon"].values
    df.loc[~isnew, "Latitude"] = old_db.Latitude.values; df.loc[~isnew, "Longitude"] = old_db.Longitude.values
    Dn = np.linalg.norm(xy[isnew][:, None] - xy[isnew][None], axis=-1); ln = lab[isnew]
    span = max(Dn[np.ix_(ln == s, ln == s)].max() for s in np.unique(ln))
    OUT.mkdir()
    df[["file_name", "Latitude", "Longitude"]].to_csv(OUT / "train.csv", index=False)
    df.to_csv(OUT / "photos.csv", index=False)
    o = df.new == 0
    oxy = np.stack([R * np.radians(df.Longitude[o]) * c0, R * np.radians(df.Latitude[o]) * c0 / c0], 1)
    pxy = np.stack([R * np.radians(old_db.Longitude) * c0, R * np.radians(old_db.Latitude)], 1)
    ch = np.linalg.norm(oxy - pxy, axis=1)
    nxy = np.stack([R * np.radians(df.Longitude[isnew]) * c0, R * np.radians(df.Latitude[isnew])], 1)
    near = np.linalg.norm(nxy[:, None] - pxy[None], axis=-1).min(1)
    print(f"{len(df)} photos ({int(isnew.sum())} new in {len(np.unique(ln))} new groups, max span {span:.1f} m); "
          f"old labels moved: max {ch.max():.3f} m; new photo -> nearest old photo: median {np.median(near):.1f} m, "
          f"{int((near > 5).sum())} photos > 5 m away")


if __name__ == "__main__":
    main()
