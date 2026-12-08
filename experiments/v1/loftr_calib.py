"""Label-free threshold for the LoFTR check (rule fixed before looking at the samples):
m = 99th percentile of LoFTR inliers between our own photos and shortlisted own photos > 30 m away (= surely the wrong
place), over the 100 own photos (leave-station-out, same 100 as region_*.py), LoFTR long edge 256, shortlist 30.
Then the gated pipeline (LoFTR only if <= 5 of 9 cells kept, i.e. >= 4 never-seen cells) is evaluated on the 10 samples.
Outputs: v1/loftr_calib_out.txt, report_materials/results/loftr_calib_out.txt
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe loftr_calib.py
"""
import importlib.util, math, sys, time, types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SUB = ROOT / "submission_knn_mask"
DB_CSV, SAMP = ROOT / "dataset_all" / "train.csv", ROOT / "5190 final template" / "train"
CKPT = ROOT / "loftr_env" / "torch_home" / "hub" / "checkpoints" / "loftr_outdoor.ckpt"
EXCL, R_EARTH, N_OWN, K, K_KNN, T_KNN, LONG, GATE, FAR, PCT = 2.5, 6371000.0, 100, 30, 10, 0.1, 256, 5, 30.0, 99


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
    gq, kept_q = descr(sa_paths, True); go, kept_o = descr([db_paths[i] for i in own_idx], False)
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

    t0 = time.time(); wrong = []
    for j, i in enumerate(own_idx):
        d = np.linalg.norm(xydb - xydb[i], axis=1)
        order = np.argsort(-np.where(d <= EXCL, -np.inf, sims_o[j]))[:K]
        inl = inliers(db_paths[i], order)
        wrong.extend(inl[d[order] > FAR].tolist())
    wrong = np.array(wrong)
    m = int(np.ceil(np.percentile(wrong, PCT)))
    print(f"own photos done {time.time() - t0:.0f} s", flush=True)

    L = [f"LoFTR long {LONG}, shortlist {K}. Wrong-place inliers (own photos vs shortlisted own photos > {FAR:.0f} m, "
         f"n = {len(wrong)}): p50 {np.percentile(wrong, 50):.0f}, p90 {np.percentile(wrong, 90):.0f}, "
         f"p95 {np.percentile(wrong, 95):.0f}, p99 {np.percentile(wrong, 99):.0f}, max {wrong.max()}",
         f"=> threshold m = ceil(p{PCT}) = {m};  gate: LoFTR only if kept cells <= {GATE} of 9",
         f"own photos that would pass the gate: {(kept_o <= GATE).sum()}/{N_OWN}",
         "\n=== 10 course samples ===",
         "file          kept  A err | LoFTR best (dist) 2nd | used  | final err"]
    errs_A, errs = [], []
    for i, f in enumerate(sa.file_name):
        order = np.argsort(-sims_q[i]); top = order[:K_KNN]
        w = np.exp((sims_q[i][top] - sims_q[i][top].max()) / T_KNN); w /= w.sum(); A = w @ xydb[top]
        eA = float(np.linalg.norm(A - xyq[i])); pos, used, extra = A, "A", ""
        if kept_q[i] <= GATE:
            inl = inliers(sa_paths[i], order[:K]); j = int(np.argmax(inl))
            dj = float(np.linalg.norm(xydb[order[j]] - xyq[i]))
            extra = f"{inl[j]:4d} ({dj:5.1f} m) {np.sort(inl)[-2]:4d}"
            if inl[j] >= m:
                pos, used = xydb[order[j]], "LoFTR"
        else:
            extra = "   - (  not run) -  "
        e = float(np.linalg.norm(pos - xyq[i])); errs_A.append(eA); errs.append(e)
        L.append(f"{f:13s} {kept_q[i]:4d} {eA:6.1f} | {extra} | {used:5s} | {e:6.1f}")
    L.append(f"\nmean: knn_mask {np.mean(errs_A):.2f} m  ->  knn_mask + gated LoFTR {np.mean(errs):.2f} m   "
             f"(median {np.median(errs_A):.2f} -> {np.median(errs):.2f})")
    L.append("Caveat: only 10 test images, 8 from one spot. Gate and percentile rule fixed before looking at the samples.")
    out = "\n".join(L); print(out)
    (HERE / "loftr_calib_out.txt").write_text(out + "\n", encoding="utf-8")
    (ROOT / "report_materials" / "results" / "loftr_calib_out.txt").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
