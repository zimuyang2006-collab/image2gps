"""Holdout test of LoFTR on EVERY photo (no gate): fusion retrieval (DINOv2 cls448 + D_ho, top-3, T=0.2) gives answer A
and the candidate list; LoFTR (outdoor, long edge 256, same matching/RANSAC as the submission) checks the top-K
candidates; if the best has >= m inliers its position is used, else A. m = 15 (learned earlier on synthetic photos,
not tuned here); other m shown for information. Database 984 photos, queries 96 photos of 14 unseen stations.
Output: v1/holdout_loftr_all_out.txt, report_materials/results/holdout_loftr_all_out.txt
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe holdout_loftr_all.py
"""
import importlib.util, math, sys, time, types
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
        if s < 1:
            g = g.resize((round(g.size[0] * s), round(g.size[1] * s)), Image.BICUBIC)
        return torch.from_numpy(np.asarray(g, dtype=np.float32) / 255.0)[None, None].to(dev)

    def fmat(p1, p2):
        if len(p1) < 8:
            return 0
        cv2.setRNGSeed(0)
        _, mk = cv2.findFundamentalMat(p1.astype(np.float32), p2.astype(np.float32), cv2.FM_RANSAC, 1.5, 0.999, 5000)
        return 0 if mk is None else int(mk.sum())

    cache = {}; t0 = time.time(); rows = []
    with torch.no_grad():
        for q in range(len(iva)):
            o = np.argsort(-S[q])[:KMAX]; fq = lf.extract_features(grey(iva[q])); inl = []
            for c in itr[o]:
                if c not in cache:
                    cache[c] = lf.extract_features(grey(c))
                out = lf({"features0": fq, "features1": cache[c]}); k = out["confidence"] >= 0.5
                inl.append(fmat(out["keypoints0"][k].cpu().numpy(), out["keypoints1"][k].cpu().numpy()))
            v = S[q, o[:3]]; w = np.exp((v - v.max()) / 0.2); w /= w.sum()
            rows.append((P[iva[q]], w @ P[itr[o[:3]]], itr[o], np.array(inl)))
    print(f"LoFTR done {time.time() - t0:.0f} s on {dev}", flush=True)

    L = ["holdout (96 photos of 14 unseen stations, database 984), retrieval = DINOv2 cls448 + D_ho, A = top-3 T=0.2",
         f"retrieval only (A): mean {np.mean([np.linalg.norm(a - t) for t, a, _, _ in rows]):.2f} m", "",
         "LoFTR on every photo: K candidates checked, accept best if >= m inliers (m = 15 fixed beforehand)",
         "   K   m   mean   median   >25m   accepted"]
    for K in (5, 10, 20, 30):
        for mm in (10, 15, 20, 30):
            e, acc = [], 0
            for t, a, c, v in rows:
                vv = v[:K]; j = int(np.argmax(vv))
                p = P[c[j]] if vv[j] >= mm else a; acc += vv[j] >= mm; e.append(np.linalg.norm(p - t))
            e = np.array(e)
            L.append(f"  {K:3d} {mm:3d}  {e.mean():6.2f}  {np.median(e):6.2f}  {(e > 25).mean():5.1%}   {acc:3d}/96"
                     + ("   <- m fixed beforehand" if mm == 15 else ""))
    # diagnosis of the remaining large errors (K = 30, m = 15)
    L += ["", "photos still > 25 m after LoFTR (K 30, m 15): is a photo within 10 m among the 30 candidates, and how many",
          "inliers does it get compared with the photo LoFTR chose?",
          "   final err | chosen photo: inliers, dist | best photo within 10 m: inliers, rank | candidates within 10 m"]
    for t, a, c, v in rows:
        j = int(np.argmax(v)); p = P[c[j]] if v[j] >= 15 else a; e = np.linalg.norm(p - t)
        if e <= 25:
            continue
        d = np.linalg.norm(P[c] - t, axis=1); near = np.where(d < 10)[0]
        nb = f"{v[near].max():4d}, rank {near[np.argmax(v[near])] + 1:2d}" if len(near) else "   none in top 30"
        L.append(f"   {e:8.1f}  | {v[j]:4d}, {d[j]:6.1f} m        | {nb:24s} | {len(near)}")
    out = "\n".join(L); print(out)
    (HERE / "holdout_loftr_all_out.txt").write_text(out + "\n", encoding="utf-8")
    (ROOT / "report_materials" / "results" / "holdout_loftr_all_out.txt").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
