"""Holdout test of a 224-only pipeline (course rule: prepare_data images must be resized to 224 x 224).
Every QUERY feature comes from the 224 x 224 image exactly as torchvision Resize((224, 224)) makes it (aspect squashed):
  ConvNeXt (unchanged, feat_dho.npz), SALAD on the 224 image, DINOv2-S patch VLAD on the 224 image, LoFTR on its grey.
DATABASE (own photos, prepared at build time) in two variants:
  db224 : database processed exactly like the queries (224 x 224 squashed)
  dbhi  : database at the v6 resolutions (SALAD 322x322, VLAD long edge 322 with its vocabulary, LoFTR grey long edge 320)
LoFTR minimum inliers m in {10, 15, 20}; final rule (ratio, power) in {(0.3, 2) v6.1, (0.5, 1) v6}; K 7 sparse / 10 dense.
Reference (v6.1, high-res queries): sparse 10.62 m, dense 6.30 m.
Output: v1/holdout_224_out.txt, report_materials/results/holdout_224_out.txt
Usage (from v1, TORCH_HOME=../dinov2_env/torch_home):  ..\\.venv5190\\Scripts\\python.exe holdout_224.py
"""
import math, sys, time, types
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import transforms

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
ALL, HO = ROOT / "dataset_all" / "train.csv", ROOT / "dataset_holdout"
CKPT = ROOT / "loftr_env" / "torch_home" / "hub" / "checkpoints" / "loftr_outdoor.ckpt"
R = 6371000.0
sys.path.insert(0, str(HERE))
from dino_vlad import kmeans, vlad, MEAN, STD   # noqa: E402
import salad_model                               # noqa: E402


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
    rs = transforms.Resize((224, 224))
    sq = [rs(im) for im in imgs]                                   # what prepare_data's 224 x 224 image contains
    t0 = time.time()

    def norm(im):
        x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255).permute(2, 0, 1)
        return (x - MEAN) / STD

    def asp(im, L=322):
        s = L / max(im.size); w = max(14, round(im.width * s / 14) * 14); h = max(14, round(im.height * s / 14) * 14)
        return im.resize((w, h), Image.BICUBIC)

    # SALAD
    sal = salad_model.load_salad(ROOT / "vpr_env" / "checkpoints").eval().to(dev)
    with torch.no_grad():
        S224 = torch.cat([F.normalize(sal(torch.stack([norm(im) for im in sq[i:i + 32]]).to(dev)).float(), dim=1).cpu()
                          for i in range(0, len(sq), 32)]).numpy()
    sal.cpu(); del sal
    S322 = np.load(HERE / "salad_sq322.npz")["db"]
    print(f"salad done {time.time() - t0:.0f} s", flush=True)

    # DINOv2-S VLAD
    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True).eval().to(dev)

    @torch.no_grad()
    def tok(im):
        return F.normalize(dino.forward_features(norm(im)[None].to(dev))["x_norm_patchtokens"][0].float(), dim=1).cpu()

    T224 = [tok(im) for im in sq]; T322 = [tok(asp(im)) for im in imgs]
    del dino

    def vl_space(Tfit):
        torch.manual_seed(0)
        C = kmeans(torch.cat([Tfit[i][torch.randperm(len(Tfit[i]))[:100]] for i in itr]), 64)
        V = torch.stack([vlad(t, C) for t in Tfit]).numpy(); mu = V[itr].mean(0)
        _, _, Vt = np.linalg.svd(V[itr] - mu, full_matrices=False)

        def enc(Ts):
            X = (torch.stack([vlad(t, C) for t in Ts]).numpy() - mu) @ Vt[:256].T
            return X / np.linalg.norm(X, axis=1, keepdims=True)
        return enc

    enc224 = vl_space(T224); V224 = enc224(T224)
    enc322 = vl_space(T322); V322 = enc322(T322); V224in322 = enc322(T224)   # queries 224 in the 322 vocabulary
    print(f"vlad done {time.time() - t0:.0f} s", flush=True)
    CX = np.load(HERE / "feat_dho.npz")["db"]

    # retrieval variants: (query feats, db feats) per component
    retr = {"db224": [(CX, CX), (V224, V224), (S224, S224)],
            "dbhi": [(CX, CX), (V224in322, V322), (S224, S322)]}

    # LoFTR
    lm = types.ModuleType("lv"); exec(compile(LOFTR_SRC, "lv", "exec"), lm.__dict__)
    lf = lm.LoFTR(pretrained=None); lf.load_state_dict(torch.load(CKPT, map_location="cpu")["state_dict"])
    lf = lf.eval().to(dev); fc, pc = {}, {}

    def grey(i, mode):
        if mode == "224":
            g = sq[i].convert("L")
        else:
            g = imgs[i].convert("L"); s = 320 / max(g.size)
            g = g.resize((round(g.size[0] * s), round(g.size[1] * s)), Image.BICUBIC)
        return torch.from_numpy(np.asarray(g, dtype=np.float32) / 255.0)[None, None].to(dev)

    @torch.no_grad()
    def inl(q, c, dbmode):
        key = (q, c, dbmode)
        if key not in pc:
            for i, md in ((q, "224"), (c, dbmode)):
                if (i, md) not in fc:
                    fc[(i, md)] = lf.extract_features(grey(i, md))
            o = lf({"features0": fc[(q, "224")], "features1": fc[(c, dbmode)]}); k = o["confidence"] >= 0.5
            a, b = o["keypoints0"][k].cpu().numpy(), o["keypoints1"][k].cpu().numpy(); v = 0
            if len(a) >= 8:
                cv2.setRNGSeed(0)
                _, mk = cv2.findFundamentalMat(a.astype(np.float32), b.astype(np.float32), cv2.FM_RANSAC, 1.5, 0.999, 5000)
                v = 0 if mk is None else int(mk.sum())
            pc[key] = v
        return pc[key]

    z = lambda s: (s - s.mean()) / s.std()
    station_mates = [np.where((Dist[q] <= 2.5) & (np.arange(len(al)) != q))[0] for q in iva]
    dbs = {"sparse": ([itr] * len(iva), 7), "dense": ([np.concatenate([itr, sm]) for sm in station_mates], 10)}
    out = ["holdout, 224-only queries (reference v6.1 with high-res queries: sparse 10.62 m, dense 6.30 m)",
           " database  retrieval  LoFTR-db   m  ratio pow |  mean  median  >25m  >50m"]
    for dbn, (DBS, K) in dbs.items():
        for rn, parts in retr.items():
            lists = []
            for qi, q in enumerate(iva):
                db = DBS[qi]; s = sum(z(fq[q] @ fd[db].T) for fq, fd in parts)
                o = db[np.argsort(-s)][:K]; sv = np.sort(s)[::-1][:3]
                w3 = np.exp((sv - sv[0]) / 0.2); w3 /= w3.sum(); lists.append((q, o, w3 @ P[o[:3]]))
            eA = np.array([np.linalg.norm(A - P[q]) for q, _, A in lists])
            out.append(f" {dbn:8s}  {rn:9s}  A only              | {eA.mean():6.2f} {np.median(eA):6.2f} "
                       f"{(eA > 25).mean():5.1%} {(eA > 50).mean():5.1%}")
            for lmode in ("224", "320"):
                V_ = {q: np.array([inl(q, c, lmode) for c in o], dtype=float) for q, o, _ in lists}
                for m in (10, 15, 20):
                    for ratio, pw in ((0.3, 2), (0.5, 1)):
                        e = []
                        for q, o, A in lists:
                            v = V_[q]; b = v.max()
                            if b >= m:
                                sel = v >= max(m, ratio * b); w = v[sel] ** pw; p = (w @ P[o[sel]]) / w.sum()
                            else:
                                p = A
                            e.append(np.linalg.norm(p - P[q]))
                        e = np.array(e)
                        out.append(f" {dbn:8s}  {rn:9s}  {lmode:7s}  {m:3d}  {ratio:4.1f} {pw:3d} | {e.mean():6.2f} "
                                   f"{np.median(e):6.2f} {(e > 25).mean():5.1%} {(e > 50).mean():5.1%}")
            print(f"  {dbn} {rn} done {time.time() - t0:.0f} s", flush=True)
    txt = "\n".join(out); print(txt)
    (HERE / "holdout_224_out.txt").write_text(txt + "\n", encoding="utf-8")
    (ROOT / "report_materials" / "results" / "holdout_224_out.txt").write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
