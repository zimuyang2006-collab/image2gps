"""Read-only: does COLOUR find the right place for the hard images once the new objects are removed (hand masks)?
Colour descriptor = HSV hue x saturation histogram (18 x 8 bins, pixels with V < 0.15 ignored), whole remaining area,
and the same per 3x3 region (spatial colour layout). Compared with all 1080 own photos (histogram intersection).
Reports rank of the first own photo within 10 m and the error of the top-1 / top-5 mean.
Output: v1/color_check_out.txt, report_materials/results/color_check_out.txt
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe color_check.py
"""
import math
from pathlib import Path
import numpy as np, pandas as pd, cv2
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
db = pd.read_csv(ROOT / "dataset_all" / "train.csv"); SAMP = ROOT / "5190 final template" / "train"
sa = pd.read_csv(SAMP / "metadata.csv")
lat0, lon0 = db.Latitude.mean(), db.Longitude.mean()
xy = lambda la, lo: np.stack([6371000 * np.radians(np.asarray(lo) - lon0) * math.cos(math.radians(lat0)),
                              6371000 * np.radians(np.asarray(la) - lat0)], -1)
P = xy(db.Latitude, db.Longitude)
MASKS = {"IMG_7182.jpg": [(0.58, 0.46, 1.0, 1.0), (0.0, 0.70, 0.60, 0.84)],
         "IMG_7183.jpg": [(0.08, 0.44, 1.0, 0.92)],
         "IMG_6664.jpg": [(0.0, 0.55, 0.72, 1.0)],
         "IMG_7178.jpg": [], "IMG_7181.jpg": []}
HB, SB = 18, 8


def hists(im, boxes=()):
    a = np.asarray(im.convert("RGB").resize((192, 256) if im.height > im.width else (256, 192)))
    hsv = cv2.cvtColor(a, cv2.COLOR_RGB2HSV)
    H, W = hsv.shape[:2]
    valid = hsv[..., 2] >= 0.15 * 255
    yy, xx = np.mgrid[0:H, 0:W]
    for x0, y0, x1, y1 in boxes:
        valid &= ~((xx >= x0 * W) & (xx <= x1 * W) & (yy >= y0 * H) & (yy <= y1 * H))
    hb = (hsv[..., 0].astype(int) * HB // 180).clip(0, HB - 1); sb = (hsv[..., 1].astype(int) * SB // 256).clip(0, SB - 1)
    code = hb * SB + sb
    out = [np.bincount(code[valid], minlength=HB * SB).astype(float)]
    for r in range(3):
        for c in range(3):
            m = valid & (yy * 3 // H == r) & (xx * 3 // W == c)
            out.append(np.bincount(code[m], minlength=HB * SB).astype(float))
    out = [h / max(h.sum(), 1) for h in out]
    return np.stack(out), np.array([valid[(yy * 3 // H == r) & (xx * 3 // W == c)].mean() for r in range(3) for c in range(3)])


DBH = [hists(ImageOps.exif_transpose(Image.open(ROOT / "dataset_all" / f)))[0] for f in db.file_name]
DBH = np.stack(DBH)                                                                  # [N,10,bins]
L = []
for n, boxes in MASKS.items():
    r = sa[sa.file_name == n].iloc[0]
    d = np.linalg.norm(P - xy(r.Latitude, r.Longitude), axis=1)
    qh, cov = hists(ImageOps.exif_transpose(Image.open(SAMP / n)), boxes)
    s_glob = np.minimum(DBH[:, 0], qh[0]).sum(1)
    w = (cov >= 0.3).astype(float)                                                  # only regions mostly kept
    s_lay = (np.minimum(DBH[:, 1:], qh[None, 1:]).sum(2) * w).sum(1) / max(w.sum(), 1)
    for name, s in (("colour, whole remaining area", s_glob), ("colour, 3x3 layout", s_lay)):
        o = np.argsort(-s); rk = int(np.where(d[o] < 10)[0][0]) + 1
        L.append(f"{n} {name:30s}: first photo within 10 m at rank {rk:4d} / 1080 | top-1 error {d[o[0]]:6.1f} m | "
                 f"top-5 mean error {np.linalg.norm(P[o[:5]].mean(0) - xy(r.Latitude, r.Longitude)):6.1f} m")
        print(L[-1])
out = "\n".join(L) + "\n"
(HERE / "color_check_out.txt").write_text(out, encoding="utf-8")
(ROOT / "report_materials" / "results" / "color_check_out.txt").write_text(out, encoding="utf-8")
