"""Read-only: LoFTR on CPU at smaller sizes. For the 3 hard images (hand masks) and IMG_7178: inliers of the best photo
within 10 m vs the best photo > 30 m (all photos within 30 m + 60 random farther ones), and CPU time per pair.
Usage (from v1, PowerShell):
  $env:PYTHONPATH="..\\loftr_env\\lib"; $env:TORCH_HOME="..\\loftr_env\\torch_home"; ..\\.venv5190\\Scripts\\python.exe loftr_speed_check.py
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
torch.set_num_threads(4)                     # a modest grading machine
net = LoFTR(pretrained="outdoor").eval()


def grey(path, long):
    g = ImageOps.exif_transpose(Image.open(path)).convert("L"); s = long / max(g.size)
    g = g.resize((round(g.size[0] * s), round(g.size[1] * s)), Image.BICUBIC)
    a = np.asarray(g, dtype=np.float32) / 255.0
    H, W = a.shape; a = a[:H - H % 8, :W - W % 8]
    return torch.from_numpy(a)[None, None]


@torch.no_grad()
def match(q, c, boxes):
    out = net({"image0": q, "image1": c})
    k0, k1, cf = out["keypoints0"].numpy(), out["keypoints1"].numpy(), out["confidence"].numpy()
    H, W = q.shape[-2:]; keep = cf >= 0.5
    for x0, y0, x1, y1 in boxes:
        keep &= ~((k0[:, 0] >= x0 * W) & (k0[:, 0] <= x1 * W) & (k0[:, 1] >= y0 * H) & (k0[:, 1] <= y1 * H))
    k0, k1 = k0[keep], k1[keep]
    if len(k0) < 8:
        return 0
    cv2.setRNGSeed(0)
    _, m = cv2.findFundamentalMat(k0.astype(np.float32), k1.astype(np.float32), cv2.FM_RANSAC, 1.5, 0.999, 5000)
    return 0 if m is None else int(m.sum())


L = []
for long in (384, 320, 256):
    rng = np.random.RandomState(0)
    for n, boxes in MASKS.items():
        r = sa[sa.file_name == n].iloc[0]; d = np.linalg.norm(P - xy(r.Latitude, r.Longitude), axis=1)
        sel = np.concatenate([np.where(d <= 30)[0], rng.choice(np.where(d > 30)[0], 60, replace=False)])
        q = grey(SAMP / n, long); t0 = time.time()
        s = np.array([match(q, grey(ROOT / "dataset_all" / db.file_name[i], long), boxes) for i in sel])
        dt = (time.time() - t0) / len(sel); ds = d[sel]; o = np.argsort(-s)
        L.append(f"long {long} {n}: best within 10 m {s[ds < 10].max():4d} | best > 30 m {s[ds > 30].max():4d} | "
                 f"top-1 error {ds[o[0]]:5.1f} m | CPU {dt:.2f} s/pair (4 threads)")
        print(L[-1], flush=True)
out = "\n".join(L) + "\n"
(HERE / "loftr_speed_check_out.txt").write_text(out, encoding="utf-8")
(ROOT / "report_materials" / "results" / "loftr_speed_check_out.txt").write_text(out, encoding="utf-8")
