"""Full pipeline on the holdout split with different retrievals + LoFTR multi-photo rule (as submission_dino_v2):
  retrievals: base = z(D_ho) + z(DINOv2 cls448)  |  vlad = DINOv2 patch VLAD (L448, k64, PCA 256, vocabulary/PCA on
              the 984)  |  vlad+base
  answer A = softmax(T=0.2) weighted mean of top-3; LoFTR on the top K (7, 10) candidates; if best >= m (20), the
  inlier-weighted mean of candidates with >= max(m, best/2) inliers.
Output: v1/holdout_pipeline_vlad_out.txt, report_materials/results/holdout_pipeline_vlad_out.txt
Usage (from v1, TORCH_HOME=../dinov2_env/torch_home):  ..\\.venv5190\\Scripts\\python.exe holdout_pipeline_vlad.py
"""
import math, sys, time, types
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
ALL, HO = ROOT / "dataset_all" / "train.csv", ROOT / "dataset_holdout"
CKPT = ROOT / "loftr_env" / "torch_home" / "hub" / "checkpoints" / "loftr_outdoor.ckpt"
R, LONG, KMAX = 6371000.0, 256, 10
sys.path.insert(0, str(HERE))
from dino_vlad import kmeans, vlad, MEAN, STD   # noqa: E402


def main():
    from loftr_vendor_src import LOFTR_SRC
    al = pd.read_csv(ALL); tr = pd.read_csv(HO / "train.csv"); va = pd.read_csv(HO / "val.csv")
    row = {f: i for i, f in enumerate(al.file_name)}
    itr = np.array([row[f] for f in tr.file_name]); iva = np.array([row[f] for f in va.file_name])
    lat0, lon0 = al.Latitude.mean(), al.Longitude.mean()
    P = np.stack([R * np.radians(al.Longitude - lon0) * math.cos(math.radians(lat0)), R * np.radians(al.Latitude - lat0)], 1)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    load = lambda i: ImageOps.exif_transpose(Image.open(ALL.parent / al.file_name[i])).convert("RGB")
    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True).eval().to(dev)

    def tokens(im, L=448):
        s = L / max(im.size); w = max(14, round(im.width * s / 14) * 14); h = max(14, round(im.height * s / 14) * 14)
        x = torch.from_numpy(np.asarray(im.resize((w, h), Image.BICUBIC), dtype=np.float32) / 255).permute(2, 0, 1)
        with torch.no_grad():
            t = dino.forward_features((((x - MEAN) / STD)[None]).to(dev))["x_norm_patchtokens"][0]
        return F.normalize(t.float(), dim=1).cpu()

    T = [tokens(load(i)) for i in range(len(al))]
    torch.manual_seed(0)
    C = kmeans(torch.cat([T[i][torch.randperm(len(T[i]))[:100]] for i in itr]), 64)
    V = torch.stack([vlad(t, C) for t in T]).numpy()
    mu = V[itr].mean(0); _, _, Vt = np.linalg.svd(V[itr] - mu, full_matrices=False)
    E = (V - mu) @ Vt[:256].T; E /= np.linalg.norm(E, axis=1, keepdims=True)
    Dh = np.load(HERE / "feat_dho.npz")["db"]; Dd = np.load(HERE / "dino_cls448.npz")["db"]
    z = lambda S: (S - S.mean(1, keepdims=True)) / S.std(1, keepdims=True)
    base = z(Dh[iva] @ Dh[itr].T) + z(Dd[iva] @ Dd[itr].T); vl = z(E[iva] @ E[itr].T)
    rets = {"base": base, "vlad": vl, "vlad+base": vl + base}

    lm = types.ModuleType("lv"); exec(compile(LOFTR_SRC, "lv", "exec"), lm.__dict__)
    lf = lm.LoFTR(pretrained=None); lf.load_state_dict(torch.load(CKPT, map_location="cpu")["state_dict"])
    lf = lf.eval().to(dev)

    def grey(i):
        g = load(i).convert("L"); s = LONG / max(g.size)
        g = g.resize((round(g.size[0] * s), round(g.size[1] * s)), Image.BICUBIC) if s < 1 else g
        return torch.from_numpy(np.asarray(g, dtype=np.float32) / 255.0)[None, None].to(dev)

    def fmat(p1, p2):
        if len(p1) < 8:
            return 0
        cv2.setRNGSeed(0)
        _, mk = cv2.findFundamentalMat(p1.astype(np.float32), p2.astype(np.float32), cv2.FM_RANSAC, 1.5, 0.999, 5000)
        return 0 if mk is None else int(mk.sum())

    cache, qf, inl_cache = {}, {}, {}

    @torch.no_grad()
    def inl(q, c):
        key = (q, c)
        if key not in inl_cache:
            if q not in qf:
                qf[q] = lf.extract_features(grey(iva[q]))
            if c not in cache:
                cache[c] = lf.extract_features(grey(c))
            o = lf({"features0": qf[q], "features1": cache[c]}); k = o["confidence"] >= 0.5
            inl_cache[key] = fmat(o["keypoints0"][k].cpu().numpy(), o["keypoints1"][k].cpu().numpy())
        return inl_cache[key]

    L = ["holdout: 96 photos of 14 unseen stations, database 984; LoFTR multi-photo rule as submission_dino_v2",
         " retrieval    K   m |  mean  median  >25m  >50m   (A only: mean  >25m)"]
    t0 = time.time()
    for name, S in rets.items():
        o = np.argsort(-S, 1)[:, :KMAX]
        A = []
        for q in range(len(iva)):
            v = S[q, o[q, :3]]; w = np.exp((v - v.max()) / 0.2); w /= w.sum(); A.append(w @ P[itr[o[q, :3]]])
        A = np.array(A); eA = np.linalg.norm(A - P[iva], axis=1)
        V_ = np.array([[inl(q, itr[o[q, j]]) for j in range(KMAX)] for q in range(len(iva))], dtype=float)
        for K in (7, 10):
            for m in (15, 20):
                e = []
                for q in range(len(iva)):
                    v = V_[q, :K]; b = v.max()
                    if b >= m:
                        s = v >= max(m, b / 2); p = (v[s] @ P[itr[o[q, :K][s]]]) / v[s].sum()
                    else:
                        p = A[q]
                    e.append(np.linalg.norm(p - P[iva[q]]))
                e = np.array(e)
                L.append(f" {name:10s} {K:3d} {m:3d} | {e.mean():6.2f} {np.median(e):6.2f} {(e > 25).mean():5.1%} "
                         f"{(e > 50).mean():5.1%}   ({eA.mean():6.2f} {(eA > 25).mean():5.1%})")
        print(f"  {name} done {time.time() - t0:.0f} s", flush=True)
    out = "\n".join(L); print(out)
    (HERE / "holdout_pipeline_vlad_out.txt").write_text(out + "\n", encoding="utf-8")
    (ROOT / "report_materials" / "results" / "holdout_pipeline_vlad_out.txt").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
