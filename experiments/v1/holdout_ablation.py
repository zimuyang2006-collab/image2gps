"""Ablation + lightweight variants + 'after more photos' simulation, all on the holdout split, full pipeline
(retrieval -> answer A (top-3, T=0.2) -> LoFTR on top-7 -> inlier-weighted mean of candidates >= max(m, best/2)).
Retrieval scores (each z-scored, summed): cnx = ConvNeXt D_ho (trained on the 984 only), cls = DINOv2 ViT-S CLS,
vlad = DINOv2 patch VLAD (vocabulary/PCA on the 984). Variants: size 448 / 322, VLAD 64 words PCA 256 / 32 words PCA 128.
LoFTR variants: full (coarse + fine, RANSAC 1.5 px) / coarse only (RANSAC 4 px).
Databases:  sparse = the 984 (held-out stations completely missing = situation now)
            dense  = the 984 + the other photos of the query's own station (query itself removed) = a test spot that
                     WAS photographed (other directions), i.e. the situation after re-shooting the area densely.
Output: v1/holdout_ablation_out.txt, report_materials/results/holdout_ablation_out.txt
Usage (from v1, TORCH_HOME=../dinov2_env/torch_home):  ..\\.venv5190\\Scripts\\python.exe holdout_ablation.py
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
R, LONG, K = 6371000.0, 256, 7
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
    load = lambda i: ImageOps.exif_transpose(Image.open(ALL.parent / al.file_name[i])).convert("RGB")
    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True).eval().to(dev)

    def dfeat(im, L):
        s = L / max(im.size); w = max(14, round(im.width * s / 14) * 14); h = max(14, round(im.height * s / 14) * 14)
        x = torch.from_numpy(np.asarray(im.resize((w, h), Image.BICUBIC), dtype=np.float32) / 255).permute(2, 0, 1)
        with torch.no_grad():
            o = dino.forward_features((((x - MEAN) / STD)[None]).to(dev))
        return F.normalize(o["x_norm_clstoken"][0].float(), dim=0).cpu(), F.normalize(o["x_norm_patchtokens"][0].float(), dim=1).cpu()

    imgs = [load(i) for i in range(len(al))]
    feats = {}
    for Lsz in (448, 322):
        cl, tok = zip(*[dfeat(im, Lsz) for im in imgs])
        feats[f"cls{Lsz}"] = torch.stack(cl).numpy()
        for k, dims in ((64, 256), (32, 128)):
            torch.manual_seed(0)
            C = kmeans(torch.cat([tok[i][torch.randperm(len(tok[i]))[:100]] for i in itr]), k)
            V = torch.stack([vlad(t, C) for t in tok]).numpy()
            mu = V[itr].mean(0); _, _, Vt = np.linalg.svd(V[itr] - mu, full_matrices=False)
            E = (V - mu) @ Vt[:dims].T; feats[f"vlad{Lsz}_k{k}_p{dims}"] = E / np.linalg.norm(E, axis=1, keepdims=True)
        print(f"DINOv2 {Lsz} done", flush=True)
    feats["cnx"] = np.load(HERE / "feat_dho.npz")["db"]

    # databases per query
    station_mates = [np.where((Dist[q] <= 2.5) & (np.arange(len(al)) != q))[0] for q in iva]
    dbs = {"sparse": [itr for _ in iva], "dense": [np.concatenate([itr, sm]) for sm in station_mates]}
    combos = {
        "cnx": ["cnx"], "cls448": ["cls448"], "vlad448": ["vlad448_k64_p256"],
        "cnx+cls448": ["cnx", "cls448"], "cnx+vlad448": ["cnx", "vlad448_k64_p256"], "cls+vlad448": ["cls448", "vlad448_k64_p256"],
        "cnx+cls+vlad448 (v3)": ["cnx", "cls448", "vlad448_k64_p256"],
        "cls+vlad322": ["cls322", "vlad322_k64_p256"], "cnx+cls+vlad322": ["cnx", "cls322", "vlad322_k64_p256"],
        "cnx+cls+vlad448 small": ["cnx", "cls448", "vlad448_k32_p128"],
        "cls+vlad322 small": ["cls322", "vlad322_k32_p128"],
    }

    lm = types.ModuleType("lv"); exec(compile(LOFTR_SRC, "lv", "exec"), lm.__dict__)
    lf = lm.LoFTR(pretrained=None); lf.load_state_dict(torch.load(CKPT, map_location="cpu")["state_dict"])
    lf = lf.eval().to(dev)

    def grey(i):
        g = imgs[i].convert("L"); s = LONG / max(g.size)
        g = g.resize((round(g.size[0] * s), round(g.size[1] * s)), Image.BICUBIC) if s < 1 else g
        return torch.from_numpy(np.asarray(g, dtype=np.float32) / 255.0)[None, None].to(dev)

    def fmat(p1, p2, th):
        if len(p1) < 8:
            return 0
        cv2.setRNGSeed(0)
        _, mk = cv2.findFundamentalMat(p1.astype(np.float32), p2.astype(np.float32), cv2.FM_RANSAC, th, 0.999, 5000)
        return 0 if mk is None else int(mk.sum())

    def coarse_feat(x):
        b = lf.backbone; x3 = b.layer3(b.layer2(b.layer1(b.relu(b.bn1(b.conv1(x))))))
        return lf.pos_encoding(b.layer3_outconv(x3))

    fcache, ccache, gcache, inl = {}, {}, {}, {}

    @torch.no_grad()
    def pair(q, c, mode):
        key = (q, c, mode)
        if key in inl:
            return inl[key]
        for i in (q, c):
            if i not in gcache:
                gcache[i] = grey(i)
        if mode == "full":
            for i in (q, c):
                if i not in fcache:
                    fcache[i] = lf.extract_features(gcache[i])
            o = lf({"features0": fcache[q], "features1": fcache[c]}); k = o["confidence"] >= 0.5
            v = fmat(o["keypoints0"][k].cpu().numpy(), o["keypoints1"][k].cpu().numpy(), 1.5)
        else:
            for i in (q, c):
                if i not in ccache:
                    ccache[i] = coarse_feat(gcache[i])
            c0, c1 = ccache[q], ccache[c]
            data = {"bs": 1, "stride_c": 8, "hw0_c": c0.shape[2:], "hw1_c": c1.shape[2:]}
            f0, f1 = lf.loftr_coarse(c0.flatten(2).transpose(1, 2).contiguous(), c1.flatten(2).transpose(1, 2).contiguous(),
                                     None, None)
            lf.coarse_matching(f0, f1, data, mask_c0=None, mask_c1=None)
            k = data["mconf"] >= 0.5
            v = fmat(data["mkpts0_c"][k].cpu().numpy() + 4, data["mkpts1_c"][k].cpu().numpy() + 4, 4.0)
        inl[key] = v
        return v

    z = lambda s: (s - s.mean()) / s.std()
    L = ["holdout: 96 photos of 14 stations; pipeline = retrieval -> LoFTR top-7 multi-photo rule",
         " database  retrieval                  LoFTR   m |  mean  median  >25m  >50m | A only mean  >25m"]
    t0 = time.time()
    for dbn, DBS in dbs.items():
        for cname, parts in combos.items():
            modes = [("full", 20)] + ([("full", 15), ("coarse", 15), ("coarse", 25)] if "v3" in cname or cname == "cls+vlad322" else [])
            res = {md: [] for md in modes}; eA = []
            for qi, q in enumerate(iva):
                db = DBS[qi]
                s = sum(z(feats[p][q] @ feats[p][db].T) for p in parts)
                o = db[np.argsort(-s)]
                v3 = np.sort(s)[::-1][:3]; w = np.exp((v3 - v3.max()) / 0.2); w /= w.sum(); A = w @ P[o[:3]]
                eA.append(np.linalg.norm(A - P[q]))
                for mode, m in modes:
                    v = np.array([pair(q, c, mode) for c in o[:K]], dtype=float); b = v.max()
                    if b >= m:
                        sel = v >= max(m, b / 2); p = (v[sel] @ P[o[:K][sel]]) / v[sel].sum()
                    else:
                        p = A
                    res[(mode, m)].append(np.linalg.norm(p - P[q]))
            eA = np.array(eA)
            for (mode, m), e in res.items():
                e = np.array(e)
                L.append(f" {dbn:8s}  {cname:25s} {mode:6s} {m:3d} | {e.mean():6.2f} {np.median(e):6.2f} {(e > 25).mean():5.1%}"
                         f" {(e > 50).mean():5.1%} | {eA.mean():6.2f} {(eA > 25).mean():5.1%}")
            print(f"  {dbn} {cname} done {time.time() - t0:.0f} s", flush=True)
    out = "\n".join(L); print(out)
    (HERE / "holdout_ablation_out.txt").write_text(out + "\n", encoding="utf-8")
    (ROOT / "report_materials" / "results" / "holdout_ablation_out.txt").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
