"""Upper-bound check: hand-masked new objects (perfect step 1) + finest off-the-shelf matching (SIFT+RANSAC)
against ALL 1080 own photos. Read-only."""
import math, sys, time
from pathlib import Path
import numpy as np, pandas as pd, cv2
from PIL import Image, ImageOps

ROOT = Path(sys.argv[1]); OUT = sys.argv[2]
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
sift = cv2.SIFT_create(nfeatures=4000)
bf = cv2.BFMatcher(cv2.NORM_L2)


def feats(im, boxes=()):
    g = np.asarray(im.convert("L"))
    k, d = sift.detectAndCompute(g, None)
    pts = np.float32([p.pt for p in k]); W, H = im.size
    keep = np.ones(len(pts), bool)
    for x0, y0, x1, y1 in boxes:
        keep &= ~((pts[:, 0] >= x0 * W) & (pts[:, 0] <= x1 * W) & (pts[:, 1] >= y0 * H) & (pts[:, 1] <= y1 * H))
    d = d[keep]; d = np.sqrt(d / (d.sum(1, keepdims=True) + 1e-7)).astype(np.float32)
    return pts[keep], d


def inl(a, b):
    (pa, da), (pb, db_) = a, b
    mm = bf.knnMatch(da, db_, k=2)
    good = [m[0] for m in mm if len(m) == 2 and m[0].distance < 0.8 * m[1].distance]
    if len(good) < 8:
        return 0
    _, mask = cv2.findFundamentalMat(pa[[m.queryIdx for m in good]], pb[[m.trainIdx for m in good]],
                                     cv2.FM_RANSAC, 1.5, 0.999, 5000)
    return 0 if mask is None else int(mask.sum())


t0 = time.time()
DBF = [feats(ImageOps.exif_transpose(Image.open(ROOT / "dataset_all" / f))) for f in db.file_name]
print(f"db sift {time.time() - t0:.0f}s", flush=True)
L = []
for n, boxes in MASKS.items():
    r = sa[sa.file_name == n].iloc[0]
    d = np.linalg.norm(P - xy(r.Latitude, r.Longitude), axis=1)
    im = ImageOps.exif_transpose(Image.open(SAMP / n)).convert("RGB")
    for long in (512, 1024):
        q = im.resize((round(im.width * long / max(im.size)), round(im.height * long / max(im.size))), Image.BICUBIC)
        fq = feats(q, boxes)
        s = np.array([inl(fq, f) for f in DBF])
        o = np.argsort(-s)
        near = d < 10
        rank_near = int(np.where(near[o])[0][0]) + 1
        L.append(f"{n} long={long} masked={len(boxes) > 0} kp={len(fq[0])}: best inliers {s[o[0]]} (photo {d[o[0]]:.1f} m away); "
                 f"top8 = " + ", ".join(f"{s[j]}@{d[j]:.0f}m" for j in o[:8])
                 + f" | best within 10 m: {s[near].max()} inliers, rank {rank_near}; median over all photos {np.median(s):.0f}")
        print(L[-1], flush=True)
Path(OUT).write_text("\n".join(L) + "\n", encoding="utf-8")
