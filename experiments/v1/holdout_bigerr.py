"""Where do the remaining large errors come from, and what removes them? Holdout split, light configuration:
retrieval = z(ConvNeXt D_ho) + z(DINOv2 CLS 322) + z(VLAD 322, 64 words, PCA 256; vocabulary on the 984),
LoFTR coarse-only (RANSAC 4 px) on the top-20 candidates (counts cached, rules evaluated offline).
Databases: sparse (984) and dense (984 + other photos of the query's station).
Rules:
  base(K,m)        multi-photo rule as submission (inlier-weighted mean of candidates >= max(m, best/2)), else A
  consensus(K,m)   like base, but if the accepted candidates span > 30 m, keep only the cluster (15 m) with the largest
                   inlier sum
  hedge(K,m)       like consensus, and when LoFTR accepts nothing: weighted geometric median of the top-10 retrieval
                   positions instead of A
Error categories (> 25 m) for base(7,15): no photo within 10 m in top-7 / in top-20; LoFTR accepted wrong; fallback A.
Output: v1/holdout_bigerr_out.txt, report_materials/results/holdout_bigerr_out.txt
Usage (from v1, TORCH_HOME=../dinov2_env/torch_home):  ..\\.venv5190\\Scripts\\python.exe holdout_bigerr.py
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
R, LONG, KMAX = 6371000.0, 256, 20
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
    print("features done", flush=True)

    lm = types.ModuleType("lv"); exec(compile(LOFTR_SRC, "lv", "exec"), lm.__dict__)
    lf = lm.LoFTR(pretrained=None); lf.load_state_dict(torch.load(CKPT, map_location="cpu")["state_dict"])
    lf = lf.eval().to(dev)
    cc = {}

    @torch.no_grad()
    def cfeat(i):
        if i not in cc:
            g = imgs[i].convert("L"); s = LONG / max(g.size)
            g = g.resize((round(g.size[0] * s), round(g.size[1] * s)), Image.BICUBIC) if s < 1 else g
            x = torch.from_numpy(np.asarray(g, dtype=np.float32) / 255.0)[None, None].to(dev); b = lf.backbone
            cc[i] = lf.pos_encoding(b.layer3_outconv(b.layer3(b.layer2(b.layer1(b.relu(b.bn1(b.conv1(x))))))))
        return cc[i]

    pc = {}

    @torch.no_grad()
    def inl(q, c):
        if (q, c) not in pc:
            c0, c1 = cfeat(q), cfeat(c)
            data = {"bs": 1, "stride_c": 8, "hw0_c": c0.shape[2:], "hw1_c": c1.shape[2:]}
            f0, f1 = lf.loftr_coarse(c0.flatten(2).transpose(1, 2).contiguous(), c1.flatten(2).transpose(1, 2).contiguous(),
                                     None, None)
            lf.coarse_matching(f0, f1, data, mask_c0=None, mask_c1=None)
            k = data["mconf"] >= 0.5; a, b = data["mkpts0_c"][k].cpu().numpy() + 4, data["mkpts1_c"][k].cpu().numpy() + 4
            v = 0
            if len(a) >= 8:
                cv2.setRNGSeed(0)
                _, mk = cv2.findFundamentalMat(a.astype(np.float32), b.astype(np.float32), cv2.FM_RANSAC, 4.0, 0.999, 5000)
                v = 0 if mk is None else int(mk.sum())
            pc[(q, c)] = v
        return pc[(q, c)]

    z = lambda s: (s - s.mean()) / s.std()
    station_mates = [np.where((Dist[q] <= 2.5) & (np.arange(len(al)) != q))[0] for q in iva]
    dbs = {"sparse": [itr] * len(iva), "dense": [np.concatenate([itr, sm]) for sm in station_mates]}

    def gmed(pts, w):
        zz = w @ pts / w.sum()
        for _ in range(50):
            d = np.maximum(np.linalg.norm(pts - zz, axis=1), 1e-3); ww = w / d; zz = ww @ pts / ww.sum()
        return zz

    def cluster(pts, w, h=15.0):
        d = np.linalg.norm(pts[:, None] - pts[None], axis=-1); sc = ((d <= h) * w[None]).sum(1); j = int(np.argmax(sc))
        mem = d[j] <= h
        return (w[mem] @ pts[mem]) / w[mem].sum()

    L = ["holdout, light configuration (ConvNeXt + DINOv2 CLS/VLAD at 322, LoFTR coarse-only)"]
    t0 = time.time()
    for dbn, DBS in dbs.items():
        rows = []
        for qi, q in enumerate(iva):
            db = DBS[qi]
            s = z(CX[q] @ CX[db].T) + z(CL[q] @ CL[db].T) + z(VL[q] @ VL[db].T)
            o = np.argsort(-s); cand = db[o[:KMAX]]; sv = s[o]
            w3 = np.exp((sv[:3] - sv[0]) / 0.2); w3 /= w3.sum(); A = w3 @ P[db[o[:3]]]
            w10 = np.exp((sv[:10] - sv[0]) / 0.2)
            v = np.array([inl(q, c) for c in cand], dtype=float)
            rows.append((P[q], A, P[db[o[:10]]], w10, cand, v))
        print(f"  {dbn} LoFTR done {time.time() - t0:.0f} s", flush=True)

        def answer(r, rule, K, m):
            t, A, P10, w10, cand, v = r; vv = v[:K]; b = vv.max()
            if b >= m:
                sel = vv >= max(m, b / 2); pts = P[cand[:K][sel]]; w = vv[sel]
                if rule != "base" and np.linalg.norm(pts - pts.mean(0), axis=1).max() > 15:
                    return cluster(pts, w), "LoFTR"
                return (w @ pts) / w.sum(), "LoFTR"
            if rule == "hedge":
                return gmed(P10, w10), "A"
            return A, "A"

        L += ["", f"== {dbn}", " rule        K   m |  mean  median  >25m  >50m  accepted"]
        for rule in ("base", "consensus", "hedge"):
            for K in (7, 10, 15, 20):
                for m in (15, 20):
                    e, acc = [], 0
                    for r in rows:
                        p, how = answer(r, rule, K, m); e.append(np.linalg.norm(p - r[0])); acc += how == "LoFTR"
                    e = np.array(e)
                    L.append(f" {rule:10s} {K:3d} {m:3d} | {e.mean():6.2f} {np.median(e):6.2f} {(e > 25).mean():5.1%} "
                             f"{(e > 50).mean():5.1%}  {acc:3d}/96")
        cats = {"no photo within 10 m in top-20": 0, "within 10 m only at rank 8-20": 0, "LoFTR accepted wrong": 0,
                "fallback A wrong": 0}
        for r in rows:
            p, how = answer(r, "base", 7, 15)
            if np.linalg.norm(p - r[0]) <= 25:
                continue
            d = np.linalg.norm(P[r[4]] - r[0], axis=1)
            if not (d < 10).any():
                cats["no photo within 10 m in top-20"] += 1
            elif not (d[:7] < 10).any():
                cats["within 10 m only at rank 8-20"] += 1
            elif how == "LoFTR":
                cats["LoFTR accepted wrong"] += 1
            else:
                cats["fallback A wrong"] += 1
        L.append(" large errors of base(7,15) by cause: " + ", ".join(f"{k}: {v}" for k, v in cats.items()))
    out = "\n".join(L); print(out)
    (HERE / "holdout_bigerr_out.txt").write_text(out + "\n", encoding="utf-8")
    (ROOT / "report_materials" / "results" / "holdout_bigerr_out.txt").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
