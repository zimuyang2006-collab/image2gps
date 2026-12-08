"""Read-only upper-bound check with LoFTR (kornia, outdoor weights): can a wide-baseline matcher find the right place
for the hard images once the new objects are removed (hand masks)?
Same set-up as detector_check.py: database = all own photos within 30 m + 200 random farther ones (same RandomState(0)
draw per query), both images grey, long edge 512. Matches with confidence >= CONF whose query point lies in a mask
are dropped; score = fundamental-matrix RANSAC inliers (1.5 px). Also reported: raw number of confident matches.
Needs kornia from ../loftr_env/lib on PYTHONPATH and TORCH_HOME=../loftr_env/torch_home (weights).
Output: v1/loftr_check_out.txt, report_materials/results/loftr_check_out.txt
Usage (from v1, PowerShell):
  $env:PYTHONPATH="..\\loftr_env\\lib"; $env:TORCH_HOME="..\\loftr_env\\torch_home"; ..\\.venv5190\\Scripts\\python.exe loftr_check.py
"""
import math, time
from pathlib import Path
import numpy as np, pandas as pd, cv2, torch
from PIL import Image, ImageOps
from kornia.feature import LoFTR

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
CONF = 0.5
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
net = LoFTR(pretrained="outdoor").eval().to(dev)


def grey(path, long=512):
    g = ImageOps.exif_transpose(Image.open(path)).convert("L"); s = long / max(g.size)
    if s < 1:
        g = g.resize((round(g.size[0] * s), round(g.size[1] * s)), Image.BICUBIC)
    a = np.asarray(g, dtype=np.float32) / 255.0
    H, W = a.shape; a = a[:H - H % 8, :W - W % 8]                                     # LoFTR needs multiples of 8
    return torch.from_numpy(a)[None, None]


@torch.no_grad()
def match(q, c, boxes):
    out = net({"image0": q.to(dev), "image1": c.to(dev)})
    k0, k1, cf = out["keypoints0"].cpu().numpy(), out["keypoints1"].cpu().numpy(), out["confidence"].cpu().numpy()
    H, W = q.shape[-2:]
    keep = cf >= CONF
    for x0, y0, x1, y1 in boxes:
        keep &= ~((k0[:, 0] >= x0 * W) & (k0[:, 0] <= x1 * W) & (k0[:, 1] >= y0 * H) & (k0[:, 1] <= y1 * H))
    k0, k1 = k0[keep], k1[keep]
    if len(k0) < 8:
        return 0, len(k0)
    cv2.setRNGSeed(0)
    _, mask = cv2.findFundamentalMat(k0.astype(np.float32), k1.astype(np.float32), cv2.FM_RANSAC, 1.5, 0.999, 5000)
    return (0 if mask is None else int(mask.sum())), len(k0)


rng = np.random.RandomState(0)
L = []
for n, boxes in MASKS.items():
    r = sa[sa.file_name == n].iloc[0]; t = xy(r.Latitude, r.Longitude)
    d = np.linalg.norm(P - t, axis=1)
    near = np.where(d <= 30)[0]; far = rng.choice(np.where(d > 30)[0], 200, replace=False)
    sel = np.concatenate([near, far])
    t0 = time.time(); q = grey(SAMP / n)
    res = np.array([match(q, grey(ROOT / "dataset_all" / db.file_name[i]), boxes) for i in sel])
    s, raw = res[:, 0], res[:, 1]
    ds = d[sel]; o = np.argsort(-s)
    rk = int(np.where(ds[o] < 10)[0][0]) + 1
    mid = (ds >= 10) & (ds <= 30)
    L.append(f"{n} LoFTR  | best within 10 m {s[ds < 10].max():4d} | best 10-30 m {s[mid].max() if mid.any() else -1:4d} | "
             f"best > 30 m {s[ds > 30].max():4d} (median {np.median(s[ds > 30]):.0f}) | first photo within 10 m at rank "
             f"{rk:3d}/{len(sel)} | top-1 error {ds[o[0]]:5.1f} m | top-5: " + ", ".join(f"{s[j]}@{ds[j]:.0f}m" for j in o[:5])
             + f" | {time.time() - t0:.0f} s on {dev}")
    print(L[-1], flush=True)
out = "\n".join(L) + "\n"
(HERE / "loftr_check_out.txt").write_text(out, encoding="utf-8")
(ROOT / "report_materials" / "results" / "loftr_check_out.txt").write_text(out, encoding="utf-8")
