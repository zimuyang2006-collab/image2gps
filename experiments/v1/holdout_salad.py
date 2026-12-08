"""DINOv2-SALAD on the holdout split vs the v4.5 retrieval, full pipeline (LoFTR full on top-7, multi-photo rule m=20).
SALAD input: (a) 322x322 square (as trained) or (b) aspect kept, long edge 322 (sides multiples of 14).
Retrievals: v4.5 trio = z(D_ho) + z(DINOv2 CLS 322) + z(VLAD 322); salad; trio + salad; D_ho + salad.
Databases: sparse (984) and dense (984 + other photos of the query's station). Also recall@1/7/30 (within 10 m).
Saves SALAD descriptors of all 1080 photos + 10 samples to v1/salad_<variant>.npz.
Output: v1/holdout_salad_out.txt, report_materials/results/holdout_salad_out.txt
Usage (from v1, TORCH_HOME=../dinov2_env/torch_home):  ..\\.venv5190\\Scripts\\python.exe holdout_salad.py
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
SAMP = ROOT / "5190 final template" / "train"
CKPT = ROOT / "loftr_env" / "torch_home" / "hub" / "checkpoints" / "loftr_outdoor.ckpt"
R, LONG, K, M = 6371000.0, 256, 7, 20
sys.path.insert(0, str(HERE))
from dino_vlad import kmeans, vlad, MEAN, STD   # noqa: E402
import salad_model                              # noqa: E402


def main():
    from loftr_vendor_src import LOFTR_SRC
    al = pd.read_csv(ALL); tr = pd.read_csv(HO / "train.csv"); va = pd.read_csv(HO / "val.csv")
    sa = pd.read_csv(SAMP / "metadata.csv")
    row = {f: i for i, f in enumerate(al.file_name)}
    itr = np.array([row[f] for f in tr.file_name]); iva = np.array([row[f] for f in va.file_name])
    lat0, lon0 = al.Latitude.mean(), al.Longitude.mean()
    P = np.stack([R * np.radians(al.Longitude - lon0) * math.cos(math.radians(lat0)), R * np.radians(al.Latitude - lat0)], 1)
    Dist = np.linalg.norm(P[:, None] - P[None], axis=-1)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    imgs = [ImageOps.exif_transpose(Image.open(ALL.parent / f)).convert("RGB") for f in al.file_name]
    simgs = [ImageOps.exif_transpose(Image.open(SAMP / f)).convert("RGB") for f in sa.file_name]

    def tensor(im, L, square):
        if square:
            w = h = L
        else:
            s = L / max(im.size); w = max(14, round(im.width * s / 14) * 14); h = max(14, round(im.height * s / 14) * 14)
        x = torch.from_numpy(np.asarray(im.resize((w, h), Image.BICUBIC), dtype=np.float32) / 255).permute(2, 0, 1)
        return ((x - MEAN) / STD)[None].to(dev)

    sal = salad_model.load_salad(ROOT / "vpr_env" / "checkpoints").to(dev)
    SAL = {}
    with torch.no_grad():
        for name, sq in (("sq322", True), ("asp322", False)):
            D = torch.cat([F.normalize(sal(tensor(im, 322, sq)).float(), dim=1).cpu() for im in imgs]).numpy()
            Q = torch.cat([F.normalize(sal(tensor(im, 322, sq)).float(), dim=1).cpu() for im in simgs]).numpy()
            SAL[name] = D; np.savez(HERE / f"salad_{name}.npz", db=D, q=Q)
    del sal; torch.cuda.empty_cache()
    print("SALAD descriptors done", flush=True)

    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True).eval().to(dev)
    with torch.no_grad():
        outs = [dino.forward_features(tensor(im, 322, False)) for im in imgs]
    CL = torch.stack([F.normalize(o["x_norm_clstoken"][0].float(), dim=0).cpu() for o in outs]).numpy()
    tok = [F.normalize(o["x_norm_patchtokens"][0].float(), dim=1).cpu() for o in outs]
    torch.manual_seed(0)
    C = kmeans(torch.cat([tok[i][torch.randperm(len(tok[i]))[:100]] for i in itr]), 64)
    V = torch.stack([vlad(t, C) for t in tok]).numpy(); mu = V[itr].mean(0)
    _, _, Vt = np.linalg.svd(V[itr] - mu, full_matrices=False)
    VL = (V - mu) @ Vt[:256].T; VL /= np.linalg.norm(VL, axis=1, keepdims=True)
    CX = np.load(HERE / "feat_dho.npz")["db"]
    feats = {"cnx": CX, "cls": CL, "vlad": VL, "salad_sq": SAL["sq322"], "salad_asp": SAL["asp322"]}
    combos = {"v4.5 trio": ["cnx", "cls", "vlad"], "salad sq": ["salad_sq"], "salad asp": ["salad_asp"],
              "trio + salad sq": ["cnx", "cls", "vlad", "salad_sq"], "trio + salad asp": ["cnx", "cls", "vlad", "salad_asp"],
              "cnx + salad sq": ["cnx", "salad_sq"], "cnx + vlad + salad sq": ["cnx", "vlad", "salad_sq"]}

    lm = types.ModuleType("lv"); exec(compile(LOFTR_SRC, "lv", "exec"), lm.__dict__)
    lf = lm.LoFTR(pretrained=None); lf.load_state_dict(torch.load(CKPT, map_location="cpu")["state_dict"])
    lf = lf.eval().to(dev); fc, pc = {}, {}

    def grey(i):
        g = imgs[i].convert("L"); s = LONG / max(g.size)
        g = g.resize((round(g.size[0] * s), round(g.size[1] * s)), Image.BICUBIC) if s < 1 else g
        return torch.from_numpy(np.asarray(g, dtype=np.float32) / 255.0)[None, None].to(dev)

    @torch.no_grad()
    def inl(q, c):
        if (q, c) not in pc:
            for i in (q, c):
                if i not in fc:
                    fc[i] = lf.extract_features(grey(i))
            o = lf({"features0": fc[q], "features1": fc[c]}); k = o["confidence"] >= 0.5
            a, b = o["keypoints0"][k].cpu().numpy(), o["keypoints1"][k].cpu().numpy(); v = 0
            if len(a) >= 8:
                cv2.setRNGSeed(0)
                _, mk = cv2.findFundamentalMat(a.astype(np.float32), b.astype(np.float32), cv2.FM_RANSAC, 1.5, 0.999, 5000)
                v = 0 if mk is None else int(mk.sum())
            pc[(q, c)] = v
        return pc[(q, c)]

    z = lambda s: (s - s.mean()) / s.std()
    station_mates = [np.where((Dist[q] <= 2.5) & (np.arange(len(al)) != q))[0] for q in iva]
    dbs = {"sparse": [itr] * len(iva), "dense": [np.concatenate([itr, sm]) for sm in station_mates]}
    L = ["holdout (96 photos of 14 unseen stations); full pipeline = retrieval -> LoFTR top-7 multi-photo rule m=20",
         " database  retrieval                 | R@1    R@7    R@30  | A mean | final mean  median  >25m  >50m"]
    for dbn, DBS in dbs.items():
        for cname, parts in combos.items():
            r1 = r7 = r30 = 0; eA, eF = [], []
            for qi, q in enumerate(iva):
                db = DBS[qi]; s = sum(z(feats[p][q] @ feats[p][db].T) for p in parts)
                o = db[np.argsort(-s)]; sv = np.sort(s)[::-1]; d = Dist[q, o]
                r1 += (d[:1] < 10).any(); r7 += (d[:7] < 10).any(); r30 += (d[:30] < 10).any()
                w3 = np.exp((sv[:3] - sv[0]) / 0.2); w3 /= w3.sum(); A = w3 @ P[o[:3]]
                v = np.array([inl(q, c) for c in o[:K]], dtype=float); b = v.max()
                if b >= M:
                    sel = v >= max(M, b / 2); p = (v[sel] @ P[o[:K][sel]]) / v[sel].sum()
                else:
                    p = A
                eA.append(np.linalg.norm(A - P[q])); eF.append(np.linalg.norm(p - P[q]))
            eA, eF, n = np.array(eA), np.array(eF), len(iva)
            L.append(f" {dbn:8s}  {cname:24s} | {r1 / n:5.1%} {r7 / n:5.1%} {r30 / n:5.1%} | {eA.mean():6.2f} | "
                     f"{eF.mean():6.2f} {np.median(eF):6.2f} {(eF > 25).mean():5.1%} {(eF > 50).mean():5.1%}")
            print(L[-1], flush=True)
    out = "\n".join(L); print(out)
    (HERE / "holdout_salad_out.txt").write_text(out + "\n", encoding="utf-8")
    (ROOT / "report_materials" / "results" / "holdout_salad_out.txt").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
