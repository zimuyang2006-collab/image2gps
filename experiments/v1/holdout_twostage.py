"""Two-stage LoFTR to afford 20 candidates: stage 1 coarse-only LoFTR at long edge S1 (160 / 192) on the top-20
retrieval candidates -> keep the N with most inliers; stage 2 coarse-only LoFTR at 256 on those N -> multi-photo rule
(inlier-weighted mean of candidates >= max(m, best/2), else answer A). Light retrieval as holdout_bigerr.py
(ConvNeXt D_ho + DINOv2 CLS/VLAD at 322). Holdout, sparse and dense databases. Also CPU time per query (8 threads).
Output: v1/holdout_twostage_out.txt, report_materials/results/holdout_twostage_out.txt
Usage (from v1, TORCH_HOME=../dinov2_env/torch_home):  ..\\.venv5190\\Scripts\\python.exe holdout_twostage.py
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
R, KMAX = 6371000.0, 20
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

    lm = types.ModuleType("lv"); exec(compile(LOFTR_SRC, "lv", "exec"), lm.__dict__)
    lf = lm.LoFTR(pretrained=None); lf.load_state_dict(torch.load(CKPT, map_location="cpu")["state_dict"]); lf.eval()

    def grey_t(i, S):
        g = imgs[i].convert("L"); s = S / max(g.size)
        g = g.resize((max(16, round(g.size[0] * s)), max(16, round(g.size[1] * s))), Image.BICUBIC)
        return torch.from_numpy(np.asarray(g, dtype=np.float32) / 255.0)[None, None]

    def cfeat(net, x):
        b = net.backbone
        return net.pos_encoding(b.layer3_outconv(b.layer3(b.layer2(b.layer1(b.relu(b.bn1(b.conv1(x))))))))

    def match_batch(net, c0, c1s):
        """c0 [1,C,h,w], c1s [n,C,h,w] (same size) -> list of inlier counts (coarse, RANSAC 4 px)."""
        n = len(c1s); c0e = c0.expand(n, -1, -1, -1)
        data = {"bs": n, "stride_c": 8, "hw0_c": c0.shape[2:], "hw1_c": c1s.shape[2:]}
        f0, f1 = net.loftr_coarse(c0e.flatten(2).transpose(1, 2).contiguous(), c1s.flatten(2).transpose(1, 2).contiguous(),
                                  None, None)
        net.coarse_matching(f0, f1, data, mask_c0=None, mask_c1=None)
        k = data["mconf"] >= 0.5; bi = data["b_ids"][k].cpu().numpy()
        a, b = data["mkpts0_c"][k].cpu().numpy() + 4, data["mkpts1_c"][k].cpu().numpy() + 4
        out = []
        for t in range(n):
            s = bi == t
            if s.sum() < 8:
                out.append(0); continue
            cv2.setRNGSeed(0)
            _, mk = cv2.findFundamentalMat(a[s].astype(np.float32), b[s].astype(np.float32), cv2.FM_RANSAC, 4.0, 0.999, 5000)
            out.append(0 if mk is None else int(mk.sum()))
        return out

    lfg = lf.to(dev); feats = {}

    @torch.no_grad()
    def counts(q, cands, S):
        def f(i):
            if (i, S) not in feats:
                feats[(i, S)] = cfeat(lfg, grey_t(i, S).to(dev))
            return feats[(i, S)]
        out = {}
        groups = {}
        for c in cands:
            groups.setdefault(tuple(f(c).shape), []).append(c)
        for cs in groups.values():
            for c, v in zip(cs, match_batch(lfg, f(q), torch.cat([f(c) for c in cs]))):
                out[c] = v
        return np.array([out[c] for c in cands], dtype=float)

    z = lambda s: (s - s.mean()) / s.std()
    station_mates = [np.where((Dist[q] <= 2.5) & (np.arange(len(al)) != q))[0] for q in iva]
    dbs = {"sparse": [itr] * len(iva), "dense": [np.concatenate([itr, sm]) for sm in station_mates]}
    L = ["holdout, light retrieval (ConvNeXt + DINOv2 CLS/VLAD 322); LoFTR coarse-only, multi-photo rule"]
    for dbn, DBS in dbs.items():
        rows = []
        for qi, q in enumerate(iva):
            db = DBS[qi]; s = z(CX[q] @ CX[db].T) + z(CL[q] @ CL[db].T) + z(VL[q] @ VL[db].T)
            o = np.argsort(-s); cand = db[o[:KMAX]]; sv = s[o]
            w3 = np.exp((sv[:3] - sv[0]) / 0.2); w3 /= w3.sum(); A = w3 @ P[db[o[:3]]]
            rows.append((P[q], A, cand, {S: counts(q, cand, S) for S in (160, 192, 256)}))
        L += ["", f"== {dbn}", " stage-1 size  screen K  keep N   m |  mean  median  >25m  >50m"]

        def evaluate(S1, K1, N, m):
            e = []
            for t, A, cand, cnt in rows:
                if S1 is None:
                    idx = np.arange(K1)
                else:
                    idx = np.argsort(-cnt[S1][:K1], kind="stable")[:N]
                v = cnt[256][idx]; b = v.max()
                if b >= m:
                    sel = v >= max(m, b / 2); p = (v[sel] @ P[cand[idx][sel]]) / v[sel].sum()
                else:
                    p = A
                e.append(np.linalg.norm(p - t))
            return np.array(e)

        for S1, K1, N in [(None, 7, 7), (None, 20, 20), (160, 20, 3), (160, 20, 5), (160, 20, 7), (192, 20, 5),
                          (192, 20, 7)]:
            for m in (15, 20):
                e = evaluate(S1, K1, N, m)
                L.append(f" {('-' if S1 is None else S1):>12}  {K1:8d}  {N:6d} {m:3d} | {e.mean():6.2f} {np.median(e):6.2f} "
                         f"{(e > 25).mean():5.1%} {(e > 50).mean():5.1%}")
        print(f"  {dbn} done", flush=True)

    # CPU time per query (8 threads): stage 1 on 20 candidates + stage 2 on N, candidate features included
    lfc = lf.to("cpu"); torch.set_num_threads(8); cv2.setNumThreads(8)
    with torch.no_grad():
        for S1, N in ((None, 7), (None, 20), (160, 5), (160, 7), (192, 7)):
            t0 = time.perf_counter()
            for rep in range(3):
                q = int(iva[rep]); cand = [int(c) for c in itr[:20]]
                if S1 is not None:
                    match_batch(lfc, cfeat(lfc, grey_t(q, S1)), torch.cat([cfeat(lfc, grey_t(c, S1)) for c in cand]))
                    cand = cand[:N]
                else:
                    cand = cand[:N]
                c1 = [cfeat(lfc, grey_t(c, 256)) for c in cand]
                shp = {}
                for t_ in c1:
                    shp.setdefault(tuple(t_.shape), []).append(t_)
                for grp in shp.values():
                    match_batch(lfc, cfeat(lfc, grey_t(q, 256)), torch.cat(grp))
            L.append(f" CPU time per query, stage-1 {S1 or '-'} on 20, stage-2 256 on {N}: {(time.perf_counter() - t0) / 3:.2f} s")
    out = "\n".join(L); print(out)
    (HERE / "holdout_twostage_out.txt").write_text(out + "\n", encoding="utf-8")
    (ROOT / "report_materials" / "results" / "holdout_twostage_out.txt").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
