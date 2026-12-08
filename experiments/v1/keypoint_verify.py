"""Read-only: re-rank the knn_mask shortlist by KEYPOINT matching + geometric verification (never tried before).

Why: every earlier step-2 attempt compared CNN grid cells (14x14, 3x3 ...). Grid cells on campus are not distinctive
(brick, windows, trees look alike everywhere), so per-cell matches are mostly random. Classic local keypoints
(SIFT) are distinctive points, and RANSAC keeps only matches that agree on ONE camera geometry (any scale, rotation,
viewpoint change), so objects that are new in the test photo simply produce no inliers and are ignored.

For every query:
  shortlist = top-K own photos by the knn_mask descriptor (samples: never-seen 3x3 cells removed; own photos: whole
              image, own station within 2.5 m excluded = leave-station-out), as in mode_vote.py / recall_check.py
  for each candidate: RootSIFT (long edge 512 px, as the own photos), mutual-free 2-NN matching, Lowe ratio 0.8,
              fundamental matrix by RANSAC (1.5 px, 0.999) -> score = number of inliers
Decisions (fixed in advance):
  A           knn_mask mean (k=10, T=0.1)  = current submission
  V top-1     candidate with most inliers, if it has >= m inliers, else A
  V top-3 med medoid of the 3 candidates with most inliers (each >= m; otherwise fall back to A)
  V wmean     inlier-weighted mean of the candidates with >= m inliers, else A
m in {12, 20, 30, 50} and K in {30, 50} are chosen on the 100 own photos (leave-station-out, same 100 as region_*.py)
by the mean error of "V top-1"; the 10 course samples are evaluated once with that choice. Full grid printed.
Outputs: v1/keypoint_verify_out.txt, report_materials/results/keypoint_verify_out.txt
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe keypoint_verify.py
"""
import importlib.util, math, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SUB = ROOT / "submission_knn_mask"
DB_CSV, SAMP = ROOT / "dataset_all" / "train.csv", ROOT / "5190 final template" / "train"
EXCL, R_EARTH, N_OWN = 2.5, 6371000.0, 100
KS, MS, K_KNN, T_KNN = [30, 50], [12, 20, 30, 50], 10, 0.1
LONG, RATIO, RANSAC_PX = 512, 0.8, 1.5


def main():
    import cv2
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from PIL import Image, ImageOps

    cv2.setNumThreads(8)
    spec = importlib.util.spec_from_file_location("knn_mask_sub", SUB / "model.py")
    mod = importlib.util.module_from_spec(spec); sys.modules["knn_mask_sub"] = mod; spec.loader.exec_module(mod)
    sub = mod.Model(SUB / "model.pt").eval(); net = sub.model; bb = net.backbone
    S = sub.cfg["scale_m"]; lat0, lon0 = sub.cfg["origin"]
    xydb = net.db_xy.numpy().astype(np.float64) * S
    db = pd.read_csv(DB_CSV); sa = pd.read_csv(SAMP / "metadata.csv")
    db_paths = [DB_CSV.parent / f for f in db.file_name]; sa_paths = [SAMP / f for f in sa.file_name]
    N = len(db)
    to_xy = lambda lat, lon: np.stack([R_EARTH * np.radians(np.asarray(lon) - lon0) * math.cos(math.radians(lat0)),
                                       R_EARTH * np.radians(np.asarray(lat) - lat0)], -1)
    xyq = to_xy(sa.Latitude, sa.Longitude)
    assert np.abs(to_xy(db.Latitude, db.Longitude) - xydb).max() < 0.5, "database order mismatch"

    @torch.no_grad()
    def descr(paths, masked):
        out = []
        for i in range(0, len(paths), 32):
            x = torch.stack([sub._prepare(p) for p in paths[i:i + 32]]).float()
            f4 = bb.features(x)
            if masked:
                keep = net.keep_cells(f4)
                a = (keep.float() @ net.area.flatten(1)).clamp(max=1).view(-1, 1, 7, 7)
                g = bb.classifier((f4 * a).sum((2, 3), keepdim=True) / a.sum((2, 3), keepdim=True))
            else:
                g = bb.classifier(bb.avgpool(f4))
            out.append(F.normalize(g.float(), dim=1))
        return torch.cat(out)

    print("CNN descriptors ..."); t0 = time.time()
    gq = descr(sa_paths, True)
    own_idx = np.random.RandomState(0).choice(N, N_OWN, replace=False)
    go = descr([db_paths[i] for i in own_idx], False)
    sims_q = (gq @ net.db_feat.t()).numpy(); sims_o = (go @ net.db_feat.t()).numpy()
    print(f"  {time.time() - t0:.0f} s")

    sift = cv2.SIFT_create(nfeatures=2000)

    def kp(path):
        im = ImageOps.exif_transpose(Image.open(path)).convert("L")
        s = LONG / max(im.size)
        if s < 1:
            im = im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.BICUBIC)
        k, d = sift.detectAndCompute(np.asarray(im), None)
        if d is None or len(k) < 8:
            return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
        d = d / (d.sum(1, keepdims=True) + 1e-7); d = np.sqrt(d).astype(np.float32)          # RootSIFT
        return np.float32([p.pt for p in k]), d

    print("SIFT on 1080 own photos + 10 samples ..."); t0 = time.time()
    KP = [kp(p) for p in db_paths]; KQ = [kp(p) for p in sa_paths]
    print(f"  {time.time() - t0:.0f} s, mean keypoints own {np.mean([len(k[0]) for k in KP]):.0f}, "
          f"samples {np.mean([len(k[0]) for k in KQ]):.0f}")
    bf = cv2.BFMatcher(cv2.NORM_L2)

    def inliers(a, b):
        (pa, da), (pb, db_) = a, b
        if len(da) < 8 or len(db_) < 8:
            return 0
        mm = bf.knnMatch(da, db_, k=2)
        good = [m[0] for m in mm if len(m) == 2 and m[0].distance < RATIO * m[1].distance]
        if len(good) < 8:
            return 0
        p1 = pa[[m.queryIdx for m in good]]; p2 = pb[[m.trainIdx for m in good]]
        Fm, mask = cv2.findFundamentalMat(p1, p2, cv2.FM_RANSAC, RANSAC_PX, 0.999, 5000)
        return 0 if mask is None else int(mask.sum())

    KMAX = max(KS)
    queries = []                                                          # (kind, true xy, order, inlier counts)
    print("matching ..."); t0 = time.time()
    for i in range(len(sa)):
        order = np.argsort(-sims_q[i])
        queries.append(("sample", xyq[i], order, np.array([inliers(KQ[i], KP[c]) for c in order[:KMAX]])))
    for j, i in enumerate(own_idx):
        d = np.linalg.norm(xydb - xydb[i], axis=1)
        s = np.where(d <= EXCL, -np.inf, sims_o[j]); order = np.argsort(-s)
        queries.append(("own", xydb[i], order, np.array([inliers(KP[i], KP[c]) for c in order[:KMAX]])))
        print(f"  own {j + 1}/{N_OWN}", end="\r")
    print(f"\n  {time.time() - t0:.0f} s for {len(queries) * KMAX} pairs")

    def medoid(P):
        return P[int(np.argmin(np.linalg.norm(P[:, None] - P[None], axis=-1).sum(1)))]

    def decide(order, sims_row, inl, K, m):
        top = order[:K_KNN]; w = np.exp((sims_row[top] - sims_row[top].max()) / T_KNN); w /= w.sum()
        posA = w @ xydb[top]
        c, n = order[:K], inl[:K]
        r = np.argsort(-n, kind="stable"); c, n = c[r], n[r]
        ok = n >= m
        out = {"A knn_mask mean (k10)": posA}
        out["V top-1"] = xydb[c[0]] if ok[0] else posA
        out["V top-3 medoid"] = medoid(xydb[c[:3]]) if ok[:3].all() else (xydb[c[0]] if ok[0] else posA)
        out["V inlier-weighted mean"] = (n[ok] @ xydb[c[ok]]) / n[ok].sum() if ok.any() else posA
        return out, c, n, ok[0]

    def evaluate(K, m):
        res = {"sample": {}, "own": {}}; info = []
        qi = 0
        for kind, true, order, inl in queries:
            row = sims_q[qi] if kind == "sample" else sims_o[qi - len(sa)]
            out, c, n, fired = decide(order, row, inl, K, m)
            for name, pos in out.items():
                res[kind].setdefault(name, []).append(float(np.linalg.norm(pos - true)))
            if kind == "sample":
                dA = np.linalg.norm(xydb[order[:K]] - true, axis=1); dV = np.linalg.norm(xydb[c] - true, axis=1)
                rk = lambda d: int(np.argmax(d < 10)) + 1 if (d < 10).any() else -1
                info.append((rk(dA), rk(dV), int(n[0]), int(n[1]) if len(n) > 1 else 0, fired,
                             int(inl[:K][dA < 10].max()) if (dA < 10).any() else -1))
            qi += 1
        return res, info

    grid = {(K, m): evaluate(K, m) for K in KS for m in MS}
    key = "V top-1"
    best = min(grid, key=lambda p: np.mean(grid[p][0]["own"][key]))
    res, info = grid[best]

    base = np.array([33.8, 2.5, 2.4, 12.2, 8.0, 4.6, 20.4, 5.5, 18.1, 2.5])
    L = [f"chosen on 100 own photos (LSO) by mean of '{key}':  K = {best[0]}, min inliers m = {best[1]}",
         f"SIFT long edge {LONG}px, RootSIFT, Lowe ratio {RATIO}, fundamental-matrix RANSAC {RANSAC_PX}px",
         "\n=== 10 course samples (chosen parameters) ===",
         f"{'submission knn_mask (leaderboard 25.72 m)':40s} mean {base.mean():6.2f}  median {np.median(base):6.2f}  >25m {(base > 25).sum()}"]
    for name, e in res["sample"].items():
        e = np.array(e); L.append(f"{name:40s} mean {e.mean():6.2f}  median {np.median(e):6.2f}  >25m {(e > 25).sum()}")
    L.append("\nper sample: error m | rank of first photo within 10 m: knn_mask -> after re-rank"
             " | inliers best / 2nd | used V? | best inliers among photos within 10 m")
    names = list(res["sample"])
    L.append(f"{'':14s}" + "".join(f"{n[:22]:>24s}" for n in names))
    for i, f in enumerate(sa.file_name):
        a, v, n1, n2, fired, nt = info[i]
        L.append(f"{f:14s}" + "".join(f"{res['sample'][n][i]:24.1f}" for n in names)
                 + f"  | {a:3d} -> {v:3d} | {n1:4d} / {n2:4d} | {'yes' if fired else 'no ':3s} | {nt:4d}")
    L.append("\n=== 100 own photos, leave-station-out (chosen parameters) ===")
    for name, e in res["own"].items():
        e = np.array(e); L.append(f"{name:40s} mean {e.mean():6.2f}  median {np.median(e):6.2f}")
    L.append(f"\n=== full grid, mean m (own LSO used to choose; sample columns only for transparency) ===")
    L.append(f"{'K':>4s} {'m':>4s} {'own A':>7s} {'own V1':>7s} {'own V3':>7s} {'own Vw':>7s} | "
             f"{'smp A':>7s} {'smp V1':>7s} {'smp V3':>7s} {'smp Vw':>7s}")
    for (K, m), (r_, _) in grid.items():
        mo = [np.mean(r_["own"][n]) for n in names]; ms = [np.mean(r_["sample"][n]) for n in names]
        L.append(f"{K:4d} {m:4d} " + " ".join(f"{x:7.2f}" for x in mo) + " | " + " ".join(f"{x:7.2f}" for x in ms))
    L.append("\nCaveat: only 10 test images, 8 from one spot. Own photos: same 100 as region_*.py (RandomState(0)).")
    out = "\n".join(L); print(out)
    (HERE / "keypoint_verify_out.txt").write_text(out + "\n", encoding="utf-8")
    (ROOT / "report_materials" / "results" / "keypoint_verify_out.txt").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
