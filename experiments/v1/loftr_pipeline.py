"""Full pipeline simulation (no hand masks): knn_mask shortlist (top-30) -> SIFT check (>= 50 inliers: take that photo)
-> otherwise LoFTR check on the same 30 (>= m inliers: take that photo) -> otherwise knn_mask answer A.
LoFTR size (long edge) and m are chosen on the 100 own photos (leave-station-out, same 100 as region_*.py), by mean
error of the whole pipeline; then the 10 course samples are evaluated once. Experiment runs LoFTR on GPU if present
(accuracy does not depend on the device). Full grid printed.
Needs ../loftr_env/lib on PYTHONPATH and TORCH_HOME=../loftr_env/torch_home.
Outputs: v1/loftr_pipeline_out.txt, report_materials/results/loftr_pipeline_out.txt
Usage (from v1, PowerShell):
  $env:PYTHONPATH="..\\loftr_env\\lib"; $env:TORCH_HOME="..\\loftr_env\\torch_home"; ..\\.venv5190\\Scripts\\python.exe loftr_pipeline.py
"""
import importlib.util, math, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SUB = ROOT / "submission_knn_mask"
DB_CSV, SAMP = ROOT / "dataset_all" / "train.csv", ROOT / "5190 final template" / "train"
EXCL, R_EARTH, N_OWN, K, K_KNN, T_KNN = 2.5, 6371000.0, 100, 30, 10, 0.1
SIFT_M = 50
SIZES, MS = [256, 320], [15, 20, 30, 40, 60]


def main():
    import cv2, pandas as pd, torch, torch.nn.functional as F
    from PIL import Image, ImageOps
    from kornia.feature import LoFTR

    spec = importlib.util.spec_from_file_location("knn_mask_sub", SUB / "model.py")
    mod = importlib.util.module_from_spec(spec); sys.modules["knn_mask_sub"] = mod; spec.loader.exec_module(mod)
    sub = mod.Model(SUB / "model.pt").eval(); net = sub.model; bb = net.backbone
    S = sub.cfg["scale_m"]; lat0, lon0 = sub.cfg["origin"]
    xydb = net.db_xy.numpy().astype(np.float64) * S
    db = pd.read_csv(DB_CSV); sa = pd.read_csv(SAMP / "metadata.csv")
    db_paths = [DB_CSV.parent / f for f in db.file_name]; sa_paths = [SAMP / f for f in sa.file_name]
    N = len(db)
    xyq = np.stack([R_EARTH * np.radians(sa.Longitude - lon0) * math.cos(math.radians(lat0)),
                    R_EARTH * np.radians(sa.Latitude - lat0)], 1)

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

    own_idx = np.random.RandomState(0).choice(N, N_OWN, replace=False)
    sims_q = (descr(sa_paths, True) @ net.db_feat.t()).numpy()
    sims_o = (descr([db_paths[i] for i in own_idx], False) @ net.db_feat.t()).numpy()
    queries = []                                                   # (kind, query path, true xy, sims row, order)
    for i in range(len(sa)):
        queries.append(("sample", sa_paths[i], xyq[i], sims_q[i], np.argsort(-sims_q[i])))
    for j, i in enumerate(own_idx):
        s = np.where(np.linalg.norm(xydb - xydb[i], axis=1) <= EXCL, -np.inf, sims_o[j])
        queries.append(("own", db_paths[i], xydb[i], sims_o[j], np.argsort(-s)))

    # ---- SIFT (as submission_kpv) ----
    sift = cv2.SIFT_create(nfeatures=2000); bf = cv2.BFMatcher(cv2.NORM_L2)

    def grey(path, long):
        g = ImageOps.exif_transpose(Image.open(path)).convert("L"); s = long / max(g.size)
        if s < 1:
            g = g.resize((round(g.size[0] * s), round(g.size[1] * s)), Image.BICUBIC)
        return np.asarray(g, dtype=np.uint8)

    def sift_kp(g):
        k, d = sift.detectAndCompute(g, None)
        if d is None or len(k) < 8:
            return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
        return np.float32([p.pt for p in k]), np.sqrt(d / (d.sum(1, keepdims=True) + 1e-7)).astype(np.float32)

    def fmat_inliers(p1, p2):
        if len(p1) < 8:
            return 0
        cv2.setRNGSeed(0)
        _, m = cv2.findFundamentalMat(p1.astype(np.float32), p2.astype(np.float32), cv2.FM_RANSAC, 1.5, 0.999, 5000)
        return 0 if m is None else int(m.sum())

    def sift_inl(a, b):
        (pa, da), (pb, db_) = a, b
        if len(da) < 8 or len(db_) < 8:
            return 0
        good = [m[0] for m in bf.knnMatch(da, db_, k=2) if len(m) == 2 and m[0].distance < 0.8 * m[1].distance]
        return fmat_inliers(pa[[m.queryIdx for m in good]], pb[[m.trainIdx for m in good]]) if len(good) >= 8 else 0

    t0 = time.time()
    need = sorted({c for q in queries for c in q[4][:K]})
    KP = {c: sift_kp(grey(db_paths[c], 512)) for c in need}
    SI = [np.array([sift_inl(sift_kp(grey(q[1], 512)), KP[c]) for c in q[4][:K]]) for q in queries]
    print(f"SIFT done {time.time() - t0:.0f} s", flush=True)

    # ---- LoFTR ----
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lf = LoFTR(pretrained="outdoor").eval().to(dev)

    def lt(g):
        a = g[:g.shape[0] - g.shape[0] % 8, :g.shape[1] - g.shape[1] % 8].astype(np.float32) / 255.0
        return torch.from_numpy(a)[None, None].to(dev)

    @torch.no_grad()
    def lf_inl(qt, ct):
        out = lf({"image0": qt, "image1": ct})
        keep = out["confidence"] >= 0.5
        return fmat_inliers(out["keypoints0"][keep].cpu().numpy(), out["keypoints1"][keep].cpu().numpy())

    LI = {}
    for size in SIZES:
        t0 = time.time(); cache = {}
        rows = []
        for q in queries:
            if SI[len(rows)].max() >= SIFT_M:                      # SIFT already sure: LoFTR not needed
                rows.append(None); continue
            qt = lt(grey(q[1], size))
            r = []
            for c in q[4][:K]:
                if c not in cache:
                    cache[c] = lt(grey(db_paths[c], size))
                r.append(lf_inl(qt, cache[c]))
            rows.append(np.array(r))
        LI[size] = rows
        print(f"LoFTR {size} done {time.time() - t0:.0f} s on {dev}", flush=True)

    def run(size, m):
        res = {"sample": {}, "own": {}}; fired = []
        for qi, (kind, _, true, srow, order) in enumerate(queries):
            top = order[:K_KNN]; w = np.exp((srow[top] - srow[top].max()) / T_KNN); w /= w.sum()
            A = w @ xydb[top]; c = order[:K]
            si = SI[qi]; pos_s = xydb[c[int(np.argmax(si))]] if si.max() >= SIFT_M else A
            if si.max() >= SIFT_M:
                pos, how = pos_s, "SIFT"
            elif LI[size][qi].max() >= m:
                pos, how = xydb[c[int(np.argmax(LI[size][qi]))]], "LoFTR"
            else:
                pos, how = A, "A"
            for name, p in (("A knn_mask", A), ("A + SIFT (= submission_kpv)", pos_s), ("A + SIFT + LoFTR", pos)):
                res[kind].setdefault(name, []).append(float(np.linalg.norm(p - true)))
            if kind == "sample":
                fired.append((how, int(si.max()), int(LI[size][qi].max()) if LI[size][qi] is not None else -1))
        return res, fired

    grid = {(s, m): run(s, m) for s in SIZES for m in MS}
    key = "A + SIFT + LoFTR"
    best = min(grid, key=lambda p: (round(np.mean(grid[p][0]["own"][key]), 2), p[0]))   # ties -> smaller size
    res, fired = grid[best]
    L = [f"chosen on 100 own photos (LSO) by mean of '{key}': LoFTR long edge = {best[0]}, min inliers m = {best[1]}"
         f"   (SIFT threshold {SIFT_M}, shortlist {K}, no hand masks)",
         "\n=== 10 course samples (chosen parameters) ==="]
    for name, e in res["sample"].items():
        e = np.array(e); L.append(f"{name:32s} mean {e.mean():6.2f}  median {np.median(e):6.2f}  >25m {(e > 25).sum()}")
    L.append("\nper sample: error m (A | A+SIFT | A+SIFT+LoFTR) | decided by | SIFT best inliers | LoFTR best inliers")
    for i, f in enumerate(sa.file_name):
        L.append(f"{f:14s} " + " | ".join(f"{res['sample'][n][i]:6.1f}" for n in res["sample"])
                 + f" | {fired[i][0]:5s} | {fired[i][1]:4d} | {fired[i][2]:4d}")
    L.append("\n=== 100 own photos, leave-station-out (chosen parameters) ===")
    for name, e in res["own"].items():
        e = np.array(e); L.append(f"{name:32s} mean {e.mean():6.2f}  median {np.median(e):6.2f}")
    n_lf = sum(1 for r in LI[best[0]][len(sa):] if r is not None)
    L.append(f"own photos sent to LoFTR (SIFT < {SIFT_M}): {n_lf}/{N_OWN};  samples: "
             f"{sum(1 for r in LI[best[0]][:len(sa)] if r is not None)}/10")
    L.append("\n=== full grid, mean m of 'A + SIFT + LoFTR' (own LSO used to choose; samples only for transparency) ===")
    for (s, m), (r_, _) in grid.items():
        L.append(f"size {s:4d}  m {m:3d}   own {np.mean(r_['own'][key]):6.2f}   samples {np.mean(r_['sample'][key]):6.2f}")
    L.append("\nCaveat: only 10 test images, 8 from one spot.")
    out = "\n".join(L); print(out)
    (HERE / "loftr_pipeline_out.txt").write_text(out + "\n", encoding="utf-8")
    (ROOT / "report_materials" / "results" / "loftr_pipeline_out.txt").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
