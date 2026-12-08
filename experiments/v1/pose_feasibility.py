"""Feasibility of position refinement from the essential matrix: how consistent are camera headings (yaw) of our own
photos when estimated from LoFTR matches with OTHER photos at known GPS positions?
For each own photo i (sample of 300): partners j = own photos 4-25 m away, best 12 by DINOv2 cls448 similarity.
LoFTR (long edge 256) -> RANSAC F inliers (>= 30 kept) -> essential matrix with the assumed iPhone focal length
(26 mm equiv.) -> recoverPose -> direction to camera j in camera i's frame: c = -R^T t, camera angle a = atan2(c_x, c_z).
World angle of j seen from i: theta = atan2(north, east). Heading estimate of i: psi = theta + a.
If the geometry is good, all partners give the same psi for photo i. Reported: circular spread (median absolute
deviation from the circular mean), number of usable partners. Also, for pairs, |c_y| (vertical part) as a sanity check.
Output: v1/pose_feasibility_out.txt, report_materials/results/pose_feasibility_out.txt
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe pose_feasibility.py
"""
import math, sys, time, types
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
ALL = ROOT / "dataset_all" / "train.csv"
CKPT = ROOT / "loftr_env" / "torch_home" / "hub" / "checkpoints" / "loftr_outdoor.ckpt"
R, LONG, MIN_INL, N_PHOTOS, N_PART = 6371000.0, 256, 30, 300, 12


def main():
    sys.path.insert(0, str(HERE))
    from loftr_vendor_src import LOFTR_SRC
    al = pd.read_csv(ALL); lat0, lon0 = al.Latitude.mean(), al.Longitude.mean()
    P = np.stack([R * np.radians(al.Longitude - lon0) * math.cos(math.radians(lat0)), R * np.radians(al.Latitude - lat0)], 1)
    dn = np.load(HERE / "dino_cls448.npz")["db"]; S = dn @ dn.T
    Dist = np.linalg.norm(P[:, None] - P[None], axis=-1)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lm = types.ModuleType("lv"); exec(compile(LOFTR_SRC, "lv", "exec"), lm.__dict__)
    lf = lm.LoFTR(pretrained=None); lf.load_state_dict(torch.load(CKPT, map_location="cpu")["state_dict"])
    lf = lf.eval().to(dev)
    load = lambda i: ImageOps.exif_transpose(Image.open(ALL.parent / al.file_name[i])).convert("L")

    def grey(i):
        g = load(i); s = LONG / max(g.size)
        g = g.resize((round(g.size[0] * s), round(g.size[1] * s)), Image.BICUBIC) if s < 1 else g
        return torch.from_numpy(np.asarray(g, dtype=np.float32) / 255.0)[None, None].to(dev)

    cache = {}

    def feat(i):
        if i not in cache:
            g = grey(i); cache[i] = (lf.extract_features(g), g.shape[-2:])
        return cache[i]

    def rel_dir(i, j):
        """direction to camera j in camera i's frame (unit 3-vector), or None."""
        (fi, si), (fj, sj) = feat(i), feat(j)
        out = lf({"features0": fi, "features1": fj}); k = out["confidence"] >= 0.5
        a, b = out["keypoints0"][k].cpu().numpy(), out["keypoints1"][k].cpu().numpy()
        if len(a) < MIN_INL:
            return None
        cv2.setRNGSeed(0)
        _, mk = cv2.findFundamentalMat(a.astype(np.float32), b.astype(np.float32), cv2.FM_RANSAC, 1.5, 0.999, 5000)
        if mk is None or mk.sum() < MIN_INL:
            return None
        a, b = a[mk.ravel() > 0], b[mk.ravel() > 0]
        (h0, w0), (h1, w1) = si, sj
        f0, f1 = 26 / 43.27 * math.hypot(w0, h0), 26 / 43.27 * math.hypot(w1, h1)
        n0 = (a - [w0 / 2, h0 / 2]) / f0; n1 = (b - [w1 / 2, h1 / 2]) / f1
        try:
            E, em = cv2.findEssentialMat(n0, n1, np.eye(3), method=cv2.RANSAC, prob=0.999, threshold=1.5 / f0)
            if E is None or E.shape != (3, 3):
                return None
            _, Rm, t, _ = cv2.recoverPose(E, n0, n1, np.eye(3), mask=em)
        except cv2.error:
            return None
        c = (-Rm.T @ t).ravel()
        return c / np.linalg.norm(c)

    rng = np.random.RandomState(0); photos = rng.choice(len(al), N_PHOTOS, replace=False)
    spreads, nparts, cy = [], [], []
    t0 = time.time()
    with torch.no_grad():
        for n, i in enumerate(photos):
            cand = np.where((Dist[i] >= 4) & (Dist[i] <= 25))[0]
            cand = cand[np.argsort(-S[i, cand])][:N_PART]
            psis = []
            for j in cand:
                c = rel_dir(i, j)
                if c is None:
                    continue
                cy.append(abs(c[1]))
                theta = math.atan2(P[j, 1] - P[i, 1], P[j, 0] - P[i, 0])
                psis.append(theta + math.atan2(c[0], c[2]))
            nparts.append(len(psis))
            if len(psis) >= 2:
                z = np.exp(1j * np.array(psis)); mean = np.angle(z.mean())
                dev_ = np.degrees(np.abs(np.angle(np.exp(1j * (np.array(psis) - mean)))))
                spreads.append(np.median(dev_))
            if n % 50 == 0:
                print(f"  {n}/{N_PHOTOS}  {time.time() - t0:.0f} s", flush=True)
    spreads, nparts = np.array(spreads), np.array(nparts)
    L = [f"{N_PHOTOS} own photos, partners 4-25 m away (best {N_PART} by DINOv2), LoFTR >= {MIN_INL} inliers",
         f"usable partners per photo: median {np.median(nparts):.0f}, photos with >= 2: {(nparts >= 2).mean():.0%}",
         f"heading consistency (median abs deviation from the photo's circular mean heading), over photos with >= 2:",
         f"  p25 {np.percentile(spreads, 25):.1f} deg, median {np.median(spreads):.1f} deg, p75 {np.percentile(spreads, 75):.1f}"
         f" deg, p90 {np.percentile(spreads, 90):.1f} deg",
         f"vertical part |c_y| of the direction between cameras: median {np.median(cy):.2f} (should be small, ~0.1)",
         "rule of thumb: bearing error e deg at distance d m -> about d*tan(e) m across the ray"]
    out = "\n".join(L); print(out)
    (HERE / "pose_feasibility_out.txt").write_text(out + "\n", encoding="utf-8")
    (ROOT / "report_materials" / "results" / "pose_feasibility_out.txt").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
