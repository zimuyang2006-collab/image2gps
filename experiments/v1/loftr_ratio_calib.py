"""Label-free RATIO threshold for the LoFTR check (rule fixed before looking at the samples):
For each of the 100 own photos (same 100 as region_*.py), a shortlist of 30 own photos taken ONLY from photos > 30 m
away (ordered by the knn descriptor) = a list where every candidate is the wrong place. r = best / second-best LoFTR
inliers (second floored at 1). Threshold r* = 99th percentile of r over these wrong-only lists.
Test rule: LoFTR (long edge 256, top-30 knn_mask shortlist) is used only if >= 4 of 9 cells are never seen, and its
best photo is taken only if best / second >= r* (and best >= 8, the minimum for a fundamental matrix).
All inlier counts are saved to v1/loftr_ratio_calib_counts.npz so other rules can be checked without re-running.
Outputs: v1/loftr_ratio_calib_out.txt, report_materials/results/loftr_ratio_calib_out.txt
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe loftr_ratio_calib.py
"""
import importlib.util, math, sys, time, types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SUB = ROOT / "submission_knn_mask"
DB_CSV, SAMP = ROOT / "dataset_all" / "train.csv", ROOT / "5190 final template" / "train"
CKPT = ROOT / "loftr_env" / "torch_home" / "hub" / "checkpoints" / "loftr_outdoor.ckpt"
R_EARTH, N_OWN, K, K_KNN, T_KNN, LONG, GATE, FAR, PCT = 6371000.0, 100, 30, 10, 0.1, 256, 5, 30.0, 99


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
        out, kept = [], []
        for i in range(0, len(paths), 32):
            x = torch.stack([sub._prepare(p) for p in paths[i:i + 32]]).float()
            f4 = bb.features(x); keep = net.keep_cells(f4); kept.append(keep.sum(1))
            if masked:
                a = (keep.float() @ net.area.flatten(1)).clamp(max=1).view(-1, 1, 7, 7)
                g = bb.classifier((f4 * a).sum((2, 3), keepdim=True) / a.sum((2, 3), keepdim=True))
            else:
                g = bb.classifier(bb.avgpool(f4))
            out.append(F.normalize(g.float(), dim=1))
        return torch.cat(out), torch.cat(kept).numpy()

    own_idx = np.random.RandomState(0).choice(N, N_OWN, replace=False)
    gq, kept_q = descr(sa_paths, True); go, _ = descr([db_paths[i] for i in own_idx], False)
    sims_q = (gq @ net.db_feat.t()).numpy(); sims_o = (go @ net.db_feat.t()).numpy()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lm = types.ModuleType("lv"); exec(compile(LOFTR_SRC, "lv", "exec"), lm.__dict__)
    lf = lm.LoFTR(pretrained=None); lf.load_state_dict(torch.load(CKPT, map_location="cpu")["state_dict"])
    lf = lf.eval().to(dev)

    def lt(path):
        g = ImageOps.exif_transpose(Image.open(path)).convert("L"); s = LONG / max(g.size)
        if s < 1:
            g = g.resize((round(g.size[0] * s), round(g.size[1] * s)), Image.BICUBIC)
        return torch.from_numpy(np.asarray(g, dtype=np.float32) / 255.0)[None, None].to(dev)

    def fmat(p1, p2):
        if len(p1) < 8:
            return 0
        cv2.setRNGSeed(0)
        _, m = cv2.findFundamentalMat(p1.astype(np.float32), p2.astype(np.float32), cv2.FM_RANSAC, 1.5, 0.999, 5000)
        return 0 if m is None else int(m.sum())

    cache = {}

    @torch.no_grad()
    def inliers(qpath, cands):
        fq = lf.extract_features(lt(qpath)); r = []
        for c in cands:
            if c not in cache:
                cache[c] = lf.extract_features(lt(db_paths[c]))
            o = lf({"features0": fq, "features1": cache[c]}); k = o["confidence"] >= 0.5
            r.append(fmat(o["keypoints0"][k].cpu().numpy(), o["keypoints1"][k].cpu().numpy()))
        return np.array(r)

    ratio = lambda v: np.sort(v)[-1] / max(np.sort(v)[-2], 1)
    t0 = time.time(); own_counts, own_ratio, own_best = [], [], []
    for j, i in enumerate(own_idx):
        d = np.linalg.norm(xydb - xydb[i], axis=1)
        order = np.argsort(-np.where(d <= FAR, -np.inf, sims_o[j]))[:K]             # wrong places only
        v = inliers(db_paths[i], order); own_counts.append(v); own_ratio.append(ratio(v)); own_best.append(v.max())
        print(f"  own {j + 1}/{N_OWN}  {time.time() - t0:.0f} s", flush=True)
    own_ratio = np.array(own_ratio); r_star = float(np.percentile(own_ratio, PCT))

    smp_counts, L = [], []
    L += [f"LoFTR long {LONG}, shortlist {K}. Wrong-only lists (own photos, candidates > {FAR:.0f} m), n = {N_OWN}:",
          f"  best/second ratio p50 {np.percentile(own_ratio, 50):.2f}, p90 {np.percentile(own_ratio, 90):.2f}, "
          f"p95 {np.percentile(own_ratio, 95):.2f}, p99 {np.percentile(own_ratio, 99):.2f}, max {own_ratio.max():.2f}",
          f"  best inliers p50 {np.percentile(own_best, 50):.0f}, p99 {np.percentile(own_best, 99):.0f}, max {max(own_best)}",
          f"=> ratio threshold r* = p{PCT} = {r_star:.2f}; gate: LoFTR only if kept cells <= {GATE} of 9",
          "\n=== 10 course samples ===", "file          kept  A err | LoFTR best (dist)  2nd  ratio | used  | final err"]
    errs_A, errs = [], []
    for i, f in enumerate(sa.file_name):
        order = np.argsort(-sims_q[i]); top = order[:K_KNN]
        w = np.exp((sims_q[i][top] - sims_q[i][top].max()) / T_KNN); w /= w.sum(); A = w @ xydb[top]
        eA = float(np.linalg.norm(A - xyq[i])); pos, used = A, "A"
        v = inliers(sa_paths[i], order[:K]); smp_counts.append(v)                     # all 10 saved, gate below
        j = int(np.argmax(v)); dj = float(np.linalg.norm(xydb[order[j]] - xyq[i])); rr = ratio(v)
        if kept_q[i] <= GATE and rr >= r_star and v[j] >= 8:
            pos, used = xydb[order[j]], "LoFTR"
        e = float(np.linalg.norm(pos - xyq[i])); errs_A.append(eA); errs.append(e)
        gated = "gate" if kept_q[i] <= GATE else "    "
        L.append(f"{f:13s} {kept_q[i]:4d} {eA:6.1f} | {v[j]:4d} ({dj:5.1f} m) {np.sort(v)[-2]:4d} {rr:6.2f} {gated} | "
                 f"{used:5s} | {e:6.1f}")
    L.append(f"\nmean: knn_mask {np.mean(errs_A):.2f} m  ->  knn_mask + gated LoFTR (ratio rule) {np.mean(errs):.2f} m   "
             f"(median {np.median(errs_A):.2f} -> {np.median(errs):.2f})")
    L.append("Caveat: only 10 test images, 8 from one spot. Gate and percentile rule fixed before looking at the samples.")
    out = "\n".join(L); print(out)
    np.savez(HERE / "loftr_ratio_calib_counts.npz", own_idx=own_idx, own_counts=np.array(own_counts),
             smp_counts=np.array(smp_counts), kept_q=kept_q)
    (HERE / "loftr_ratio_calib_out.txt").write_text(out + "\n", encoding="utf-8")
    (ROOT / "report_materials" / "results" / "loftr_ratio_calib_out.txt").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
