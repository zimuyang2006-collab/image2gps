"""Rules to suppress large errors, on the holdout split (96 photos of 14 unseen stations, database 984).
Retrieval = DINOv2 cls448 + D_ho (z-scored, summed), LoFTR (as in the submission) on the top-10 and top-30 candidates.
Rules (answer per photo):
  A        retrieval only: softmax(T=0.2) weighted mean of the top-3
  best     LoFTR photo with most inliers if >= m, else A                       (= submission_dino_v2 for m=20, K=10)
  multi    inlier-weighted mean of candidates with >= max(m, best/2) inliers, else A
  cluster  candidates with >= m inliers grouped by position (h m), the cluster with the largest inlier sum,
           inlier-weighted mean of that cluster; else A
  combo    score = z(retrieval) + a*log(1+inliers); best photo (single) if its inliers >= m, else A
  safeA    like 'cluster', but the fallback is the densest cluster of the top-10 retrieval photos (not top-3 mean)
Counts saved to v1/holdout_outliers_counts.npz.
Output: v1/holdout_outliers_out.txt, report_materials/results/holdout_outliers_out.txt
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe holdout_outliers.py
"""
import importlib.util, itertools, math, sys, time, types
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
R, KMAX, LONG = 6371000.0, 30, 256


def main():
    sys.path.insert(0, str(HERE))
    from loftr_vendor_src import LOFTR_SRC
    al = pd.read_csv(ALL); tr = pd.read_csv(HO / "train.csv"); va = pd.read_csv(HO / "val.csv")
    row = {f: i for i, f in enumerate(al.file_name)}
    itr = np.array([row[f] for f in tr.file_name]); iva = np.array([row[f] for f in va.file_name])
    lat0, lon0 = al.Latitude.mean(), al.Longitude.mean()
    P = np.stack([R * np.radians(al.Longitude - lon0) * math.cos(math.radians(lat0)), R * np.radians(al.Latitude - lat0)], 1)
    load = lambda i: ImageOps.exif_transpose(Image.open(ALL.parent / al.file_name[i])).convert("RGB")
    spec = importlib.util.spec_from_file_location("dho", HERE / "runs" / "D_ho" / "model.py")
    mod = importlib.util.module_from_spec(spec); sys.modules["dho"] = mod; spec.loader.exec_module(mod)
    m = mod.Model(HERE / "runs" / "D_ho" / "model.pt").eval(); bb = m.model.backbone
    with torch.no_grad():
        D = torch.cat([F.normalize(bb.classifier(bb.avgpool(bb.features(torch.stack(
            [m._prepare(load(i)) for i in range(s, min(s + 32, len(al)))]).float()))).float(), dim=1)
            for s in range(0, len(al), 32)]).numpy()
    dn = np.load(HERE / "dino_cls448.npz")["db"]
    z = lambda S: (S - S.mean(1, keepdims=True)) / S.std(1, keepdims=True)
    S = z(D[iva] @ D[itr].T) + z(dn[iva] @ dn[itr].T)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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

    t0 = time.time(); cache = {}; C, V, SC = [], [], []
    with torch.no_grad():
        for q in range(len(iva)):
            o = np.argsort(-S[q])[:KMAX]; fq = lf.extract_features(grey(iva[q])); v = []
            for c in itr[o]:
                if c not in cache:
                    cache[c] = lf.extract_features(grey(c))
                out = lf({"features0": fq, "features1": cache[c]}); k = out["confidence"] >= 0.5
                v.append(fmat(out["keypoints0"][k].cpu().numpy(), out["keypoints1"][k].cpu().numpy()))
            C.append(itr[o]); V.append(np.array(v)); SC.append(S[q, o])
    C, V, SC = np.array(C), np.array(V), np.array(SC)
    np.savez(HERE / "holdout_outliers_counts.npz", C=C, V=V, SC=SC, truth=P[iva])
    print(f"LoFTR done {time.time() - t0:.0f} s", flush=True)

    T = P[iva]

    def A_of(q, kk=3, temp=0.2):
        v = SC[q, :kk]; w = np.exp((v - v.max()) / temp); w /= w.sum(); return w @ P[C[q, :kk]]

    def densest(pts, w, h):
        d = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
        score = ((d <= h) * w[None]).sum(1); j = int(np.argmax(score)); mem = d[j] <= h
        return (w[mem] @ pts[mem]) / w[mem].sum()

    def rule(q, name, K, mth, h=15.0, a=1.0):
        c, v, sc = C[q, :K], V[q, :K], SC[q, :K]; A = A_of(q)
        if name == "A":
            return A
        if name == "best":
            j = int(np.argmax(v)); return P[c[j]] if v[j] >= mth else A
        if name == "multi":
            if v.max() < mth:
                return A
            sel = v >= max(mth, v.max() / 2); return (v[sel] @ P[c[sel]]) / v[sel].sum()
        if name in ("cluster", "safeA"):
            sel = v >= mth
            if sel.any():
                return densest(P[c[sel]], v[sel].astype(float), h)
            if name == "cluster":
                return A
            w = np.exp((SC[q, :10] - SC[q, 0]) / 0.2); return densest(P[C[q, :10]], w, h)
        if name == "combo":
            s = (sc - sc.mean()) / (sc.std() + 1e-6) + a * np.log1p(v); j = int(np.argmax(s))
            return P[c[j]] if v[j] >= mth else A
        raise ValueError(name)

    def score(name, K, mth, **kw):
        e = np.array([np.linalg.norm(rule(q, name, K, mth, **kw) - T[q]) for q in range(len(iva))])
        return e.mean(), np.median(e), (e > 25).mean(), (e > 50).mean(), e[e > 25].sum() / e.sum()

    L = ["holdout: 96 photos of 14 unseen stations, database 984; retrieval DINOv2 cls448 + D_ho; LoFTR long edge 256",
         " rule      K   m     h    a  |  mean  median  >25m   >50m  share of total error from >25m"]
    tests = [("A", 10, 0, {})]
    tests += [("best", K, mm, {}) for K in (10, 30) for mm in (15, 20, 30)]
    tests += [("multi", K, mm, {}) for K in (10, 30) for mm in (15, 20, 30)]
    tests += [("cluster", K, mm, {"h": h}) for K in (10, 30) for mm in (15, 20) for h in (10.0, 15.0, 25.0)]
    tests += [("safeA", K, mm, {"h": h}) for K in (10, 30) for mm in (15, 20) for h in (10.0, 15.0, 25.0)]
    tests += [("combo", K, mm, {"a": a}) for K in (10, 30) for mm in (15, 20) for a in (0.5, 1.0, 2.0)]
    for name, K, mm, kw in tests:
        r = score(name, K, mm, **kw)
        L.append(f" {name:8s} {K:3d} {mm:3d} {kw.get('h', 0):5.0f} {kw.get('a', 0):4.1f}  | {r[0]:6.2f} {r[1]:6.2f} "
                 f"{r[2]:6.1%} {r[3]:6.1%}  {r[4]:6.1%}")
    out = "\n".join(L); print(out)
    (HERE / "holdout_outliers_out.txt").write_text(out + "\n", encoding="utf-8")
    (ROOT / "report_materials" / "results" / "holdout_outliers_out.txt").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
