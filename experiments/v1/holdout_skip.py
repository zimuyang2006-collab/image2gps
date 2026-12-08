"""When can LoFTR be skipped without losing accuracy? Holdout, v4.5 configuration: retrieval z(D_ho) + z(DINOv2 CLS 322) +
z(VLAD 322, 64 words, PCA 256, vocabulary on the 984); full LoFTR on the top-7; multi-photo rule m=20.
Confidence signals (computed before LoFTR): spread = largest distance between the positions of the top-3 retrieval
photos; gap = fused score of rank 1 minus rank 10. Skip LoFTR (answer A) when spread <= s (and gap >= g).
Also the full v4.5 numbers (no skipping) on sparse and dense databases.
Output: v1/holdout_skip_out.txt, report_materials/results/holdout_skip_out.txt
Usage (from v1, TORCH_HOME=../dinov2_env/torch_home):  ..\\.venv5190\\Scripts\\python.exe holdout_skip.py
"""
import math, sys, types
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
R, LONG, K, M = 6371000.0, 256, 7, 20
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

    def dfeat(im, L=322):
        s = L / max(im.size); w = max(14, round(im.width * s / 14) * 14); h = max(14, round(im.height * s / 14) * 14)
        x = torch.from_numpy(np.asarray(im.resize((w, h), Image.BICUBIC), dtype=np.float32) / 255).permute(2, 0, 1)
        with torch.no_grad():
            o = dino.forward_features((((x - MEAN) / STD)[None]).to(dev))
        return F.normalize(o["x_norm_clstoken"][0].float(), dim=0).cpu(), F.normalize(o["x_norm_patchtokens"][0].float(), dim=1).cpu()

    cl, tok = zip(*[dfeat(im) for im in imgs]); CL = torch.stack(cl).numpy()
    torch.manual_seed(0)
    C = kmeans(torch.cat([tok[i][torch.randperm(len(tok[i]))[:100]] for i in itr]), 64)
    V = torch.stack([vlad(t, C) for t in tok]).numpy(); mu = V[itr].mean(0)
    _, _, Vt = np.linalg.svd(V[itr] - mu, full_matrices=False)
    VL = (V - mu) @ Vt[:256].T; VL /= np.linalg.norm(VL, axis=1, keepdims=True)
    CX = np.load(HERE / "feat_dho.npz")["db"]
    z = lambda s: (s - s.mean()) / s.std()

    lm = types.ModuleType("lv"); exec(compile(LOFTR_SRC, "lv", "exec"), lm.__dict__)
    lf = lm.LoFTR(pretrained=None); lf.load_state_dict(torch.load(CKPT, map_location="cpu")["state_dict"])
    lf = lf.eval().to(dev); fc = {}

    def grey(i):
        g = imgs[i].convert("L"); s = LONG / max(g.size)
        g = g.resize((round(g.size[0] * s), round(g.size[1] * s)), Image.BICUBIC) if s < 1 else g
        return torch.from_numpy(np.asarray(g, dtype=np.float32) / 255.0)[None, None].to(dev)

    @torch.no_grad()
    def inl(q, c):
        for i in (q, c):
            if i not in fc:
                fc[i] = lf.extract_features(grey(i))
        o = lf({"features0": fc[q], "features1": fc[c]}); k = o["confidence"] >= 0.5
        a, b = o["keypoints0"][k].cpu().numpy(), o["keypoints1"][k].cpu().numpy()
        if len(a) < 8:
            return 0
        cv2.setRNGSeed(0)
        _, mk = cv2.findFundamentalMat(a.astype(np.float32), b.astype(np.float32), cv2.FM_RANSAC, 1.5, 0.999, 5000)
        return 0 if mk is None else int(mk.sum())

    station_mates = [np.where((Dist[q] <= 2.5) & (np.arange(len(al)) != q))[0] for q in iva]
    dbs = {"sparse": [itr] * len(iva), "dense": [np.concatenate([itr, sm]) for sm in station_mates]}
    L = ["holdout, v4.5 configuration (DINOv2 322, full LoFTR top-7, multi-photo rule m=20)"]
    for dbn, DBS in dbs.items():
        rows = []
        for qi, q in enumerate(iva):
            db = DBS[qi]; s = z(CX[q] @ CX[db].T) + z(CL[q] @ CL[db].T) + z(VL[q] @ VL[db].T)
            o = db[np.argsort(-s)]; sv = np.sort(s)[::-1]
            w3 = np.exp((sv[:3] - sv[0]) / 0.2); w3 /= w3.sum(); A = w3 @ P[o[:3]]
            v = np.array([inl(q, c) for c in o[:K]], dtype=float); b = v.max()
            if b >= M:
                sel = v >= max(M, b / 2); Lp = (v[sel] @ P[o[:K][sel]]) / v[sel].sum()
            else:
                Lp = A
            spread = max(np.linalg.norm(P[o[i]] - P[o[j]]) for i in range(3) for j in range(i + 1, 3))
            rows.append((P[q], A, Lp, spread, sv[0] - sv[9]))
        eL = np.array([np.linalg.norm(r[2] - r[0]) for r in rows]); eA = np.array([np.linalg.norm(r[1] - r[0]) for r in rows])
        L += ["", f"== {dbn}: no skipping  mean {eL.mean():.2f}  median {np.median(eL):.2f}  >25m {(eL > 25).mean():.1%}  "
                  f">50m {(eL > 50).mean():.1%}   (retrieval only: {eA.mean():.2f})",
              " skip if spread <= s and gap >= g |  skipped |  mean  median  >25m  >50m"]
        for sth in (3, 5, 8, 10, 15):
            for g in (0.0, 1.0, 2.0):
                e, sk = [], 0
                for t, A, Lp, spread, gap in rows:
                    skip = spread <= sth and gap >= g; sk += skip
                    e.append(np.linalg.norm((A if skip else Lp) - t))
                e = np.array(e)
                L.append(f"   s {sth:3d} m, g {g:3.1f}               | {sk:3d}/96  | {e.mean():6.2f} {np.median(e):6.2f} "
                         f"{(e > 25).mean():5.1%} {(e > 50).mean():5.1%}")
    out = "\n".join(L); print(out)
    (HERE / "holdout_skip_out.txt").write_text(out + "\n", encoding="utf-8")
    (ROOT / "report_materials" / "results" / "holdout_skip_out.txt").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
