"""AnyLoc-style descriptor: DINOv2 ViT-S/14 patch tokens (x_norm_patchtokens) aggregated by VLAD (k-means vocabulary
fitted on the database photos only), intra-normalised, power-normalised, PCA to D dims (fitted on the database).
Evaluated on the holdout split (vocabulary + PCA fitted on the 984 database photos) alone and fused with the current
retrieval (z(D_ho) + z(DINOv2 cls448)). Metrics: recall@1/7/30 within 10 m, answer-A error, plus LoFTR-free.
Also saves the full-data version (vocabulary/PCA fitted on all 1080) to v1/dino_vlad<L>_k<k>.npz (db, q, centroids, pca).
Usage (from v1, TORCH_HOME=../dinov2_env/torch_home):  ..\\.venv5190\\Scripts\\python.exe dino_vlad.py
"""
import math, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
ALL, HO = ROOT / "dataset_all" / "train.csv", ROOT / "dataset_holdout"
SAMP = ROOT / "5190 final template" / "train"
MEAN, STD = torch.tensor([0.485, 0.456, 0.406])[:, None, None], torch.tensor([0.229, 0.224, 0.225])[:, None, None]
R = 6371000.0


def kmeans(X, k, iters=30, seed=0):
    g = torch.Generator().manual_seed(seed)
    C = X[torch.randperm(len(X), generator=g)[:k]].clone()
    for _ in range(iters):
        a = (X @ C.t()).argmax(1)
        for j in range(k):
            m = a == j
            if m.any():
                C[j] = F.normalize(X[m].mean(0), dim=0)
    return C


def vlad(tokens, C):
    """tokens [P,d] (L2-normalised), C [k,d] -> VLAD [k*d], intra + power + L2 normalised."""
    a = (tokens @ C.t()).argmax(1)
    V = torch.zeros_like(C)
    V.index_add_(0, a, tokens - C[a])
    V = F.normalize(V, dim=1)
    v = V.flatten(); v = v.sign() * v.abs().sqrt()
    return F.normalize(v, dim=0)


def main():
    al = pd.read_csv(ALL); tr = pd.read_csv(HO / "train.csv"); va = pd.read_csv(HO / "val.csv")
    sa = pd.read_csv(SAMP / "metadata.csv")
    row = {f: i for i, f in enumerate(al.file_name)}
    itr = np.array([row[f] for f in tr.file_name]); iva = np.array([row[f] for f in va.file_name])
    lat0, lon0 = al.Latitude.mean(), al.Longitude.mean()
    P = np.stack([R * np.radians(al.Longitude - lon0) * math.cos(math.radians(lat0)), R * np.radians(al.Latitude - lat0)], 1)
    Dist = np.linalg.norm(P[:, None] - P[None], axis=-1)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True).eval().to(dev)
    load = lambda p: ImageOps.exif_transpose(Image.open(p)).convert("RGB")

    def tokens(im, L):
        s = L / max(im.size); w = max(14, round(im.width * s / 14) * 14); h = max(14, round(im.height * s / 14) * 14)
        x = torch.from_numpy(np.asarray(im.resize((w, h), Image.BICUBIC), dtype=np.float32) / 255).permute(2, 0, 1)
        with torch.no_grad():
            t = dino.forward_features((((x - MEAN) / STD)[None]).to(dev))["x_norm_patchtokens"][0]
        return F.normalize(t.float(), dim=1).cpu()

    Dh = np.load(HERE / "feat_dho.npz")["db"]; Dd = np.load(HERE / "dino_cls448.npz")["db"]
    z = lambda S: (S - S.mean(1, keepdims=True)) / S.std(1, keepdims=True)
    base = z(Dh[iva] @ Dh[itr].T) + z(Dd[iva] @ Dd[itr].T)

    def metrics(S):
        o = np.argsort(-S, 1); ds = np.take_along_axis(Dist[iva][:, itr], o, 1)
        rec = [(ds[:, :k] < 10).any(1).mean() for k in (1, 7, 30)]
        err = []
        for q in range(len(iva)):
            v = S[q, o[q, :3]]; w = np.exp((v - v.max()) / 0.2); w /= w.sum()
            err.append(np.linalg.norm(w @ P[itr[o[q, :3]]] - P[iva[q]]))
        err = np.array(err)
        return rec + [err.mean(), np.median(err), (err > 25).mean()]

    L = ["holdout: 96 photos of 14 unseen stations, database 984 (vocabulary + PCA fitted on the 984 only)",
         " retrieval                      | R@1    R@7    R@30  | A mean  median  >25m"]
    r = metrics(base); L.append(f" {'base (current)':30s} | {r[0]:5.1%} {r[1]:5.1%} {r[2]:5.1%} | {r[3]:6.2f} {r[4]:6.2f} {r[5]:5.1%}")
    db_imgs = [load(ALL.parent / f) for f in al.file_name]; sa_imgs = [load(SAMP / f) for f in sa.file_name]
    for Lsz in (322, 448):
        t0 = time.time(); T = [tokens(im, Lsz) for im in db_imgs]; Tq = [tokens(im, Lsz) for im in sa_imgs]
        for k in (32, 64):
            sub = torch.cat([T[i][torch.randperm(len(T[i]))[:100]] for i in itr])
            C = kmeans(sub, k)
            V = torch.stack([vlad(t, C) for t in T]).numpy()
            mu = V[itr].mean(0); U, s, Vt = np.linalg.svd(V[itr] - mu, full_matrices=False)
            for dims in (256, 512):
                E = (V - mu) @ Vt[:dims].T; E /= np.linalg.norm(E, axis=1, keepdims=True)
                Sv = z(E[iva] @ E[itr].T)
                for name, S in ((f"vlad L{Lsz} k{k} pca{dims}", Sv), (f"vlad L{Lsz} k{k} pca{dims} + base", Sv + base)):
                    r = metrics(S)
                    L.append(f" {name:30s} | {r[0]:5.1%} {r[1]:5.1%} {r[2]:5.1%} | {r[3]:6.2f} {r[4]:6.2f} {r[5]:5.1%}")
            # full-data version for a submission: vocabulary + PCA on all 1080
            suba = torch.cat([t[torch.randperm(len(t))[:100]] for t in T]); Ca = kmeans(suba, k)
            Va = torch.stack([vlad(t, Ca) for t in T]).numpy(); Vq = torch.stack([vlad(t, Ca) for t in Tq]).numpy()
            mua = Va.mean(0); _, _, Vta = np.linalg.svd(Va - mua, full_matrices=False)
            np.savez(HERE / f"dino_vlad{Lsz}_k{k}.npz", db=Va, q=Vq, centroids=Ca.numpy(), mu=mua, pca=Vta[:512])
        print(f"L {Lsz} done {time.time() - t0:.0f} s", flush=True)
    out = "\n".join(L); print(out)
    (HERE / "dino_vlad_out.txt").write_text(out + "\n", encoding="utf-8")
    (ROOT / "report_materials" / "results" / "dino_vlad_out.txt").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
