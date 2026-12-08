"""v6 sweep on the holdout split (leaderboard now tracks holdout within ~0.5 m):
retrieval = sum of z-scores of: cnx (ConvNeXt D_ho), salad_sq (SALAD 322x322), salad_asp (SALAD aspect kept),
vlad (DINOv2-S patch VLAD 322, 64 words, PCA 256, vocabulary on the 984);
LoFTR full at long edge 256 or 320 on the top-K, multi-photo rule (inlier-weighted mean of candidates
>= max(m, best/2)), K in {7, 10}, m in {15, 20, 25}. Databases sparse (984) and dense (+ station mates).
Output: v1/holdout_v6_sweep_out.txt, report_materials/results/holdout_v6_sweep_out.txt
Usage (from v1, TORCH_HOME=../dinov2_env/torch_home):  ..\\.venv5190\\Scripts\\python.exe holdout_v6_sweep.py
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
R, KMAX = 6371000.0, 10
sys.path.insert(0, str(HERE))
from dino_vlad import kmeans, vlad, MEAN, STD   # noqa: E402


def main():
    from loftr_vendor_src import LOFTR_SRC
    al = pd.read_csv(ALL); tr = pd.read_csv(HO / "train.csv"); va = pd.read_csv(HO / "val.csv")
    row = {f: i for i, f in enumerate(al.file_name)}
    itr = np.array([row[f] for f in tr.file_name]); iva = np.array([row[f] for f in va.file_name])
    lat0, lon0 = al.Latitude.mean(), al.Longitude.mean()
    P = np.stack([R * np.radians(al.Longitude - lon0) * math.cos(math.radians(lat0)), R * np.radians(al.Latitude - lat0)], 1)
    Dist = np.linalg.norm(P[:, None] - P[None], axis=-1)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    imgs = [ImageOps.exif_transpose(Image.open(ALL.parent / f)).convert("RGB") for f in al.file_name]
    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True).eval().to(dev)

    def tok(im, L=322):
        s = L / max(im.size); w = max(14, round(im.width * s / 14) * 14); h = max(14, round(im.height * s / 14) * 14)
        x = torch.from_numpy(np.asarray(im.resize((w, h), Image.BICUBIC), dtype=np.float32) / 255).permute(2, 0, 1)
        with torch.no_grad():
            return F.normalize(dino.forward_features((((x - MEAN) / STD)[None]).to(dev))["x_norm_patchtokens"][0].float(), dim=1).cpu()

    T = [tok(im) for im in imgs]; torch.manual_seed(0)
    C = kmeans(torch.cat([T[i][torch.randperm(len(T[i]))[:100]] for i in itr]), 64)
    V = torch.stack([vlad(t, C) for t in T]).numpy(); mu = V[itr].mean(0)
    _, _, Vt = np.linalg.svd(V[itr] - mu, full_matrices=False)
    VL = (V - mu) @ Vt[:256].T; VL /= np.linalg.norm(VL, axis=1, keepdims=True)
    feats = {"cnx": np.load(HERE / "feat_dho.npz")["db"], "salad_sq": np.load(HERE / "salad_sq322.npz")["db"],
             "salad_asp": np.load(HERE / "salad_asp322.npz")["db"], "vlad": VL}
    combos = {"cnx+salad (v5c)": ["cnx", "salad_sq"], "cnx+vlad+salad": ["cnx", "vlad", "salad_sq"],
              "cnx+salad sq+asp": ["cnx", "salad_sq", "salad_asp"], "cnx+vlad+salad sq+asp": ["cnx", "vlad", "salad_sq", "salad_asp"]}
    print("features done", flush=True)

    lm = types.ModuleType("lv"); exec(compile(LOFTR_SRC, "lv", "exec"), lm.__dict__)
    lf = lm.LoFTR(pretrained=None); lf.load_state_dict(torch.load(CKPT, map_location="cpu")["state_dict"])
    lf = lf.eval().to(dev); fc, pc = {}, {}

    def grey(i, L):
        g = imgs[i].convert("L"); s = L / max(g.size)
        g = g.resize((round(g.size[0] * s), round(g.size[1] * s)), Image.BICUBIC) if s < 1 else g
        return torch.from_numpy(np.asarray(g, dtype=np.float32) / 255.0)[None, None].to(dev)

    @torch.no_grad()
    def inl(q, c, L):
        if (q, c, L) not in pc:
            for i in (q, c):
                if (i, L) not in fc:
                    fc[(i, L)] = lf.extract_features(grey(i, L))
            o = lf({"features0": fc[(q, L)], "features1": fc[(c, L)]}); k = o["confidence"] >= 0.5
            a, b = o["keypoints0"][k].cpu().numpy(), o["keypoints1"][k].cpu().numpy(); v = 0
            if len(a) >= 8:
                cv2.setRNGSeed(0)
                _, mk = cv2.findFundamentalMat(a.astype(np.float32), b.astype(np.float32), cv2.FM_RANSAC, 1.5, 0.999, 5000)
                v = 0 if mk is None else int(mk.sum())
            pc[(q, c, L)] = v
        return pc[(q, c, L)]

    z = lambda s: (s - s.mean()) / s.std()
    station_mates = [np.where((Dist[q] <= 2.5) & (np.arange(len(al)) != q))[0] for q in iva]
    dbs = {"sparse": [itr] * len(iva), "dense": [np.concatenate([itr, sm]) for sm in station_mates]}
    L_ = ["holdout v6 sweep; final = LoFTR multi-photo rule", " database  retrieval                 LoFTR  K   m |  mean  median  >25m  >50m"]
    t0 = time.time(); best = {}
    for dbn, DBS in dbs.items():
        for cname, parts in combos.items():
            lists = []
            for qi, q in enumerate(iva):
                db = DBS[qi]; s = sum(z(feats[p][q] @ feats[p][db].T) for p in parts)
                o = db[np.argsort(-s)]; sv = np.sort(s)[::-1]
                w3 = np.exp((sv[:3] - sv[0]) / 0.2); w3 /= w3.sum(); lists.append((q, o[:KMAX], w3 @ P[o[:3]]))
            eA = np.array([np.linalg.norm(A - P[q]) for q, _, A in lists])
            L_.append(f" {dbn:8s}  {cname:24s}  A only        | {eA.mean():6.2f} {np.median(eA):6.2f} {(eA > 25).mean():5.1%} {(eA > 50).mean():5.1%}")
            for Lr in (256, 320):
                V_ = {q: np.array([inl(q, c, Lr) for c in o], dtype=float) for q, o, _ in lists}
                for K in (7, 10):
                    for m in (15, 20, 25):
                        e = []
                        for q, o, A in lists:
                            v = V_[q][:K]; b = v.max()
                            if b >= m:
                                sel = v >= max(m, b / 2); p = (v[sel] @ P[o[:K][sel]]) / v[sel].sum()
                            else:
                                p = A
                            e.append(np.linalg.norm(p - P[q]))
                        e = np.array(e)
                        L_.append(f" {dbn:8s}  {cname:24s} {Lr:4d} {K:3d} {m:3d} | {e.mean():6.2f} {np.median(e):6.2f} "
                                  f"{(e > 25).mean():5.1%} {(e > 50).mean():5.1%}")
            print(f"  {dbn} {cname} done {time.time() - t0:.0f} s", flush=True)
    out = "\n".join(L_); print(out)
    (HERE / "holdout_v6_sweep_out.txt").write_text(out + "\n", encoding="utf-8")
    (ROOT / "report_materials" / "results" / "holdout_v6_sweep_out.txt").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
