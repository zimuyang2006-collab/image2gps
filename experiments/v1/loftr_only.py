"""Pipeline without SIFT (no hand masks): knn_mask shortlist (top-K own photos) -> LoFTR on every shortlisted photo
-> if the best photo has >= m fundamental-matrix RANSAC inliers, its position; otherwise the knn_mask answer A.
LoFTR long edge and m chosen on the 100 own photos (leave-station-out, same 100 as region_*.py) by mean error; then
the 10 course samples are evaluated once. Runs LoFTR on GPU if present (accuracy does not depend on the device).
Uses the torch-only vendored LoFTR (v1/loftr_vendor_src.py) and the weights in ../loftr_env/torch_home.
Outputs: v1/loftr_only_out.txt, report_materials/results/loftr_only_out.txt
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe loftr_only.py
"""
import importlib.util, math, sys, time, types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SUB = ROOT / "submission_knn_mask"
DB_CSV, SAMP = ROOT / "dataset_all" / "train.csv", ROOT / "5190 final template" / "train"
CKPT = ROOT / "loftr_env" / "torch_home" / "hub" / "checkpoints" / "loftr_outdoor.ckpt"
EXCL, R_EARTH, N_OWN, K, K_KNN, T_KNN = 2.5, 6371000.0, 100, 30, 10, 0.1
SIZES, MS = [256, 320], [15, 20, 25, 30, 40, 50]


def main():
    import cv2, pandas as pd, torch, torch.nn.functional as F
    from PIL import Image, ImageOps
    sys.path.insert(0, str(HERE))
    from loftr_vendor_src import LOFTR_SRC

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
    print("shortlists ready", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lm = types.ModuleType("loftr_vendor"); exec(compile(LOFTR_SRC, "loftr_vendor", "exec"), lm.__dict__)
    lf = lm.LoFTR(pretrained=None); lf.load_state_dict(torch.load(CKPT, map_location="cpu")["state_dict"])
    lf = lf.eval().to(dev)

    def lt(path, long):
        g = ImageOps.exif_transpose(Image.open(path)).convert("L"); s = long / max(g.size)
        if s < 1:
            g = g.resize((round(g.size[0] * s), round(g.size[1] * s)), Image.BICUBIC)
        a = np.asarray(g, dtype=np.float32) / 255.0
        return torch.from_numpy(a)[None, None].to(dev)

    def fmat(p1, p2):
        if len(p1) < 8:
            return 0
        cv2.setRNGSeed(0)
        _, m = cv2.findFundamentalMat(p1.astype(np.float32), p2.astype(np.float32), cv2.FM_RANSAC, 1.5, 0.999, 5000)
        return 0 if m is None else int(m.sum())

    LI = {}
    for size in SIZES:
        t0 = time.time(); cache = {}
        rows = []
        with torch.no_grad():
            for q in queries:
                fq = lf.extract_features(lt(q[1], size))
                r = []
                for c in q[4][:K]:
                    if c not in cache:
                        cache[c] = lf.extract_features(lt(db_paths[c], size))
                    out = lf({"features0": fq, "features1": cache[c]})
                    keep = out["confidence"] >= 0.5
                    r.append(fmat(out["keypoints0"][keep].cpu().numpy(), out["keypoints1"][keep].cpu().numpy()))
                rows.append(np.array(r))
        LI[size] = rows
        print(f"LoFTR {size} done {time.time() - t0:.0f} s on {dev}", flush=True)

    def run(size, m):
        res = {"sample": {}, "own": {}}; info = []
        for qi, (kind, _, true, srow, order) in enumerate(queries):
            top = order[:K_KNN]; w = np.exp((srow[top] - srow[top].max()) / T_KNN); w /= w.sum()
            A = w @ xydb[top]; c = order[:K]; li = LI[size][qi]; j = int(np.argmax(li))
            pos = xydb[c[j]] if li[j] >= m else A
            for name, p in (("A knn_mask", A), ("A + LoFTR", pos)):
                res[kind].setdefault(name, []).append(float(np.linalg.norm(p - true)))
            if kind == "sample":
                d = np.linalg.norm(xydb[c] - true, axis=1)
                info.append((int(li[j]), int(np.sort(li)[-2]), "LoFTR" if li[j] >= m else "A",
                             int(li[d < 10].max()) if (d < 10).any() else -1))
        return res, info

    grid = {(s, m): run(s, m) for s in SIZES for m in MS}
    key = "A + LoFTR"
    best = min(grid, key=lambda p: (round(np.mean(grid[p][0]["own"][key]), 2), p[0]))   # ties -> smaller size
    res, info = grid[best]
    L = [f"chosen on 100 own photos (LSO) by mean of '{key}': LoFTR long edge = {best[0]}, min inliers m = {best[1]}"
         f"   (shortlist {K}, no SIFT, no hand masks)",
         "\n=== 10 course samples (chosen parameters) ===",
         f"{'submission_kpv (A + SIFT), for reference':32s} mean  10.64"]
    for name, e in res["sample"].items():
        e = np.array(e); L.append(f"{name:32s} mean {e.mean():6.2f}  median {np.median(e):6.2f}  >25m {(e > 25).sum()}")
    L.append("\nper sample: error m (A | A+LoFTR) | LoFTR best / 2nd inliers | used | best inliers among shortlisted photos within 10 m")
    for i, f in enumerate(sa.file_name):
        a, b2, how, nt = info[i]
        L.append(f"{f:14s} {res['sample']['A knn_mask'][i]:6.1f} | {res['sample'][key][i]:6.1f} | {a:4d} / {b2:4d} | {how:5s} | {nt:4d}")
    L.append("\n=== 100 own photos, leave-station-out (chosen parameters) ===")
    for name, e in res["own"].items():
        e = np.array(e); L.append(f"{name:32s} mean {e.mean():6.2f}  median {np.median(e):6.2f}")
    L.append("\n=== full grid, mean m of 'A + LoFTR' (own LSO used to choose; samples only for transparency) ===")
    for (s, m), (r_, _) in grid.items():
        L.append(f"size {s:4d}  m {m:3d}   own {np.mean(r_['own'][key]):6.2f}   samples {np.mean(r_['sample'][key]):6.2f}")
    L.append("\nCaveat: only 10 test images, 8 from one spot.")
    out = "\n".join(L); print(out)
    (HERE / "loftr_only_out.txt").write_text(out + "\n", encoding="utf-8")
    (ROOT / "report_materials" / "results" / "loftr_only_out.txt").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
