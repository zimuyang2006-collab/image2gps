"""Better retrieval for the holdout split without new data:
  base      z(D_ho cosine) + z(DINOv2 cls448 cosine)                      (= current submission retrieval)
  pcaw      same, after PCA whitening of each descriptor (fitted on the 984 database photos)
  proj      a learned linear projection on [DINOv2 cls448, D_ho] (frozen features), trained on the 984 database photos:
            for an anchor, positives = photos 2.5-10 m away (other stations), negatives = photos > 25 m away;
            InfoNCE loss with in-batch candidates; then z(proj cosine) (+ optionally the base score)
Metrics on the 96 held-out photos: recall@1 / @7 / @30 (a photo within 10 m among the top-k), and the error of
answer A (top-3, softmax T=0.2) -- the LoFTR step works on these candidate lists.
Saves features to v1/feat_dho.npz (D_ho whole-image descriptor of all 1080 photos).
Output: v1/retrieval_learn_out.txt, report_materials/results/retrieval_learn_out.txt
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe retrieval_learn.py
"""
import importlib.util, math, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
ALL, HO = ROOT / "dataset_all" / "train.csv", ROOT / "dataset_holdout"
R = 6371000.0


def main():
    torch.manual_seed(0); np.random.seed(0)
    al = pd.read_csv(ALL); tr = pd.read_csv(HO / "train.csv"); va = pd.read_csv(HO / "val.csv")
    row = {f: i for i, f in enumerate(al.file_name)}
    itr = np.array([row[f] for f in tr.file_name]); iva = np.array([row[f] for f in va.file_name])
    lat0, lon0 = al.Latitude.mean(), al.Longitude.mean()
    P = np.stack([R * np.radians(al.Longitude - lon0) * math.cos(math.radians(lat0)), R * np.radians(al.Latitude - lat0)], 1)
    fp = HERE / "feat_dho.npz"
    if fp.exists():
        Dh = np.load(fp)["db"]
    else:
        spec = importlib.util.spec_from_file_location("dho", HERE / "runs" / "D_ho" / "model.py")
        mod = importlib.util.module_from_spec(spec); sys.modules["dho"] = mod; spec.loader.exec_module(mod)
        m = mod.Model(HERE / "runs" / "D_ho" / "model.pt").eval(); bb = m.model.backbone
        load = lambda i: ImageOps.exif_transpose(Image.open(ALL.parent / al.file_name[i])).convert("RGB")
        with torch.no_grad():
            Dh = torch.cat([F.normalize(bb.classifier(bb.avgpool(bb.features(torch.stack(
                [m._prepare(load(i)) for i in range(s, min(s + 32, len(al)))]).float()))).float(), dim=1)
                for s in range(0, len(al), 32)]).numpy()
        np.savez(fp, db=Dh)
    Dd = np.load(HERE / "dino_cls448.npz")["db"]
    Dist = np.linalg.norm(P[:, None] - P[None], axis=-1)
    z = lambda S: (S - S.mean(1, keepdims=True)) / S.std(1, keepdims=True)
    nrm = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True)

    def metrics(S):
        """S [96,984] -> recall@1/7/30, A error mean / median / >25m."""
        o = np.argsort(-S, 1); d = Dist[iva][:, itr]; ds = np.take_along_axis(d, o, 1)
        rec = [(ds[:, :k] < 10).any(1).mean() for k in (1, 7, 30)]
        err = []
        for q in range(len(iva)):
            v = S[q, o[q, :3]]; w = np.exp((v - v.max()) / 0.2); w /= w.sum()
            err.append(np.linalg.norm(w @ P[itr[o[q, :3]]] - P[iva[q]]))
        err = np.array(err)
        return rec + [err.mean(), np.median(err), (err > 25).mean()]

    def pcaw(D, dims):
        mu = D[itr].mean(0); U, s, Vt = np.linalg.svd(D[itr] - mu, full_matrices=False)
        W = Vt[:dims].T / s[:dims] * math.sqrt(len(itr))
        return nrm((D - mu) @ W)

    res = {}
    res["base"] = z(Dh[iva] @ Dh[itr].T) + z(Dd[iva] @ Dd[itr].T)
    for dims in (128, 256):
        a, b = pcaw(Dh, dims), pcaw(Dd, min(dims, 383))
        res[f"pcaw{dims}"] = z(a[iva] @ a[itr].T) + z(b[iva] @ b[itr].T)

    # learned projection on frozen features, trained on the 984 only
    X = torch.tensor(np.concatenate([Dd, Dh], 1), dtype=torch.float32)
    Dt = torch.tensor(Dist, dtype=torch.float32)
    for out_dim, tau, steps in ((256, 0.05, 1500), (256, 0.1, 1500), (512, 0.05, 1500)):
        torch.manual_seed(0)
        W = torch.nn.Linear(X.shape[1], out_dim, bias=False)
        torch.nn.init.eye_(W.weight[:, :min(out_dim, X.shape[1])]) if out_dim <= X.shape[1] else None
        opt = torch.optim.Adam(W.parameters(), lr=1e-3, weight_decay=1e-4)
        tr_t = torch.tensor(itr)
        for step in range(steps):
            anc = tr_t[torch.randint(len(tr_t), (128,))]
            e = F.normalize(W(X[tr_t]), dim=1); ea = F.normalize(W(X[anc]), dim=1)
            logits = ea @ e.t() / tau                                   # [128, 984]
            d = Dt[anc][:, tr_t]
            pos = (d >= 2.5) & (d <= 10); neg = d > 25
            valid = pos.any(1)
            logits = logits.masked_fill(~(pos | neg), float("-inf"))
            lse_all = torch.logsumexp(logits, 1)
            lse_pos = torch.logsumexp(logits.masked_fill(~pos, float("-inf")), 1)
            loss = (lse_all - lse_pos)[valid].mean()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            E = F.normalize(W(X), dim=1).numpy()
        Sp = z(E[iva] @ E[itr].T)
        res[f"proj{out_dim}_t{tau}"] = Sp
        res[f"proj{out_dim}_t{tau}+base"] = Sp + 0.5 * res["base"]
        print(f"proj {out_dim} tau {tau}: final loss {loss.item():.3f}", flush=True)

    L = ["holdout: 96 photos of 14 unseen stations, database 984 (projections trained on the 984 only)",
         " retrieval                 | R@1    R@7    R@30  | A mean  median  >25m"]
    for k, S in res.items():
        r = metrics(S)
        L.append(f" {k:25s} | {r[0]:5.1%} {r[1]:5.1%} {r[2]:5.1%} | {r[3]:6.2f} {r[4]:6.2f} {r[5]:5.1%}")
    out = "\n".join(L); print(out)
    (HERE / "retrieval_learn_out.txt").write_text(out + "\n", encoding="utf-8")
    (ROOT / "report_materials" / "results" / "retrieval_learn_out.txt").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
