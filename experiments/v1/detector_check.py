"""Read-only upper-bound check: which OpenCV keypoint method can match the hard images once the new objects are
removed (hand masks)? Methods: SIFT, ORB, AKAZE, ASIFT (cv2.AffineFeature over SIFT, simulates tilted views).
Database for each query: all own photos within 30 m + 200 random own photos farther away (same for every method).
Score = fundamental-matrix RANSAC inliers. Reports inliers of the best photo within 10 m vs the best photo > 30 m.
Output: v1/detector_check_out.txt, report_materials/results/detector_check_out.txt
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe detector_check.py
"""
import math, time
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
         "IMG_7178.jpg": []}
METHODS = {
    "SIFT": (lambda: cv2.SIFT_create(nfeatures=2000), cv2.NORM_L2, 0.8),
    "ORB": (lambda: cv2.ORB_create(nfeatures=3000), cv2.NORM_HAMMING, 0.8),
    "ASIFT": (lambda: cv2.AffineFeature_create(cv2.SIFT_create(nfeatures=800)), cv2.NORM_L2, 0.8),
}


def grey(im, long=512):
    g = ImageOps.exif_transpose(im).convert("L"); s = long / max(g.size)
    if s < 1:
        g = g.resize((round(g.size[0] * s), round(g.size[1] * s)), Image.BICUBIC)
    return np.asarray(g, dtype=np.uint8)


def feats(det, g, boxes=()):
    k, d = det.detectAndCompute(g, None)
    if d is None:
        return np.zeros((0, 2), np.float32), None
    pts = np.float32([p.pt for p in k]); H, W = g.shape
    keep = np.ones(len(pts), bool)
    for x0, y0, x1, y1 in boxes:
        keep &= ~((pts[:, 0] >= x0 * W) & (pts[:, 0] <= x1 * W) & (pts[:, 1] >= y0 * H) & (pts[:, 1] <= y1 * H))
    return pts[keep], d[keep]


def inl(bf, ratio, a, b):
    (pa, da), (pb, db_) = a, b
    if da is None or db_ is None or len(da) < 8 or len(db_) < 8:
        return 0
    mm = bf.knnMatch(da, db_, k=2)
    good = [m[0] for m in mm if len(m) == 2 and m[0].distance < ratio * m[1].distance]
    if len(good) < 8:
        return 0
    cv2.setRNGSeed(0)
    _, mask = cv2.findFundamentalMat(pa[[m.queryIdx for m in good]], pb[[m.trainIdx for m in good]],
                                     cv2.FM_RANSAC, 1.5, 0.999, 5000)
    return 0 if mask is None else int(mask.sum())


rng = np.random.RandomState(0)
L = []
for n, boxes in MASKS.items():
    r = sa[sa.file_name == n].iloc[0]; t = xy(r.Latitude, r.Longitude)
    d = np.linalg.norm(P - t, axis=1)
    near = np.where(d <= 30)[0]; far = rng.choice(np.where(d > 30)[0], 200, replace=False)
    sel = np.concatenate([near, far])
    qim = Image.open(SAMP / n)
    for mname, (mk, norm, ratio) in METHODS.items():
        t0 = time.time(); det = mk(); bf = cv2.BFMatcher(norm)
        q = feats(det, grey(qim), boxes)
        s = np.array([inl(bf, ratio, q, feats(det, grey(Image.open(ROOT / "dataset_all" / db.file_name[i])))) for i in sel])
        ds = d[sel]; o = np.argsort(-s)
        rk = int(np.where(ds[o] < 10)[0][0]) + 1
        L.append(f"{n} {mname:6s} kp {len(q[0]):5d} | best within 10 m {s[ds < 10].max():4d} | best 10-30 m "
                 f"{s[(ds >= 10) & (ds <= 30)].max() if ((ds >= 10) & (ds <= 30)).any() else -1:4d} | best > 30 m "
                 f"{s[ds > 30].max():4d} (median {np.median(s[ds > 30]):.0f}) | first photo within 10 m at rank {rk:3d}/{len(sel)} "
                 f"| top-1 error {ds[o[0]]:5.1f} m | {time.time() - t0:.0f} s")
        print(L[-1], flush=True)
out = "\n".join(L) + "\n"
(HERE / "detector_check_out.txt").write_text(out, encoding="utf-8")
(ROOT / "report_materials" / "results" / "detector_check_out.txt").write_text(out, encoding="utf-8")
