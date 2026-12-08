"""Tune retrieval tricks and the position rule on ALL 1080 own photos, leave-station-out (own photos within 2.5 m of the
query removed from the database, also inside DBA). The 10 course samples are only printed as a check.
Descriptor sets (each L2-normalised; similarities = dot products):
  dall        D_all whole-image descriptor (samples: knn_mask masked descriptor, as the submission)
  dall+crop   mean of the above and the descriptor of the central 70 % crop (multi-scale query AND database)
  [extra]     optional .npz with another descriptor (e.g. DINOv2), given as argument: keys db [1080,d], q [10,d]
Retrieval tricks: DBA (database-side augmentation, k_dba neighbours, weights sim^3, recomputed per query without the
query's station), alpha-QE (query expansion with the top n_qe database descriptors, weights sim^3).
Position rules on the top-K list: weighted mean (softmax(s/T)), weighted geometric median, mode (densest candidate
within h metres, weighted mean of its neighbours).
Outputs: v1/retrieval_tune_out[_<tag>].txt, report_materials/results/retrieval_tune_out[_<tag>].txt
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe retrieval_tune.py [extra.npz tag]
"""
import importlib.util, itertools, math, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SUB = ROOT / "submission_knn_mask"
DB_CSV, SAMP = ROOT / "dataset_all" / "train.csv", ROOT / "5190 final template" / "train"
EXCL, R_EARTH = 2.5, 6371000.0


def main():
    import torch, torch.nn.functional as F
    from PIL import Image, ImageOps

    extra = Path(sys.argv[1]) if len(sys.argv) > 1 else None; tag = sys.argv[2] if len(sys.argv) > 2 else ""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = importlib.util.spec_from_file_location("knn_mask_sub", SUB / "model.py")
    mod = importlib.util.module_from_spec(spec); sys.modules["knn_mask_sub"] = mod; spec.loader.exec_module(mod)
    sub = mod.Model(SUB / "model.pt").eval(); net = sub.model; bb = net.backbone
    lat0, lon0 = sub.cfg["origin"]
    xydb = net.db_xy.numpy().astype(np.float64) * sub.cfg["scale_m"]
    db = pd_read(DB_CSV); sa = pd_read(SAMP / "metadata.csv")
    xyq = np.stack([R_EARTH * np.radians(sa.Longitude - lon0) * math.cos(math.radians(lat0)),
                    R_EARTH * np.radians(sa.Latitude - lat0)], 1)
    load = lambda p: ImageOps.exif_transpose(Image.open(p)).convert("RGB")

    def crop70(im):
        W, H = im.size; return im.crop((int(0.15 * W), int(0.15 * H), int(0.85 * W), int(0.85 * H)))

    @torch.no_grad()
    def desc(images, masked):
        out = []
        for i in range(0, len(images), 32):
            x = torch.stack([sub._prepare(p) for p in images[i:i + 32]]).float()
            f4 = bb.features(x)
            if masked:
                keep = net.keep_cells(f4)
                a = (keep.float() @ net.area.flatten(1)).clamp(max=1).view(-1, 1, 7, 7)
                g = bb.classifier((f4 * a).sum((2, 3), keepdim=True) / a.sum((2, 3), keepdim=True))
            else:
                g = bb.classifier(bb.avgpool(f4))
            out.append(F.normalize(g.float(), dim=1))
        return torch.cat(out).numpy()

    t0 = time.time()
    db_imgs = [load(DB_CSV.parent / f) for f in db.file_name]; sa_imgs = [load(SAMP / f) for f in sa.file_name]
    D0 = net.db_feat.numpy().astype(np.float32); Q0 = desc(sa_imgs, True)
    Dc = desc([crop70(im) for im in db_imgs], False); Qc = desc([crop70(im) for im in sa_imgs], False)
    nrm = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True)
    sets = {"dall": (D0, Q0), "dall+crop": (nrm(D0 + Dc), nrm(Q0 + Qc))}
    if extra is not None:
        z = np.load(extra); sets[f"{tag}"] = (z["db"].astype(np.float32), z["q"].astype(np.float32))
        sets[f"{tag}+dall"] = (nrm(np.concatenate([z["db"], D0], 1)), nrm(np.concatenate([z["q"], Q0], 1)))
    print(f"descriptors ready {time.time() - t0:.0f} s", flush=True)

    N = len(db)
    Dist = np.linalg.norm(xydb[:, None] - xydb[None], axis=-1)

    def retrieve(D, Qrows, excl_rows, k_dba, n_qe):
        """Qrows [M,d], excl_rows [M,N] bool -> sims [M,N] (excluded = -inf)."""
        Dt = torch.tensor(D, device=dev); Qt = torch.tensor(Qrows, device=dev)
        E = torch.tensor(excl_rows, device=dev)
        SS = Dt @ Dt.t()
        out = []
        for m in range(len(Qt)):
            e = E[m]
            if k_dba > 0:
                S = SS.masked_fill(e[None, :], -1e9)
                v, ix = S.topk(k_dba + 1, dim=1)                 # includes itself (sim 1) unless excluded
                w = v.clamp(min=0) ** 3
                Dm = F.normalize((w[..., None] * Dt[ix]).sum(1), dim=1)
            else:
                Dm = Dt
            s = (Dm @ Qt[m]).masked_fill(e, -1e9)
            if n_qe > 0:
                v, ix = s.topk(n_qe)
                q2 = F.normalize(Qt[m] + ((v.clamp(min=0) ** 3)[:, None] * Dm[ix]).sum(0), dim=0)
                s = (Dm @ q2).masked_fill(e, -1e9)
            out.append(s)
        return torch.stack(out).cpu().numpy()

    def positions(s, rule, K, T, h):
        order = np.argsort(-s)[:K]; v = s[order]; P = xydb[order]
        w = np.exp((v - v.max()) / T); w /= w.sum()
        if rule == "mean":
            return w @ P
        if rule == "gmed":
            z = w @ P
            for _ in range(50):
                d = np.maximum(np.linalg.norm(P - z, axis=1), 1e-3); ww = w / d; z = ww @ P / ww.sum()
            return z
        d2 = ((P[:, None] - P[None]) ** 2).sum(-1)
        dens = (w[None] * np.exp(-d2 / (2 * h * h))).sum(1); j = int(np.argmax(dens))
        near = np.sqrt(d2[j]) <= h
        return (w[near] @ P[near]) / w[near].sum()

    excl_own = Dist <= EXCL
    rules = [("mean", K, T, 0) for K, T in itertools.product([5, 10, 20], [0.02, 0.05, 0.1, 0.2])] + \
            [("gmed", K, T, 0) for K, T in itertools.product([10, 20], [0.05, 0.1, 0.2])] + \
            [("mode", K, T, h) for K, T, h in itertools.product([10, 20, 30], [0.05, 0.1], [10.0, 20.0])]
    L = [f"LSO on all {N} own photos (database without photos within {EXCL} m of the query); samples shown as a check"]
    best_all = []
    for name, (D, Q) in sets.items():
        for k_dba, n_qe in [(0, 0), (2, 0), (4, 0), (0, 2), (0, 5), (2, 2), (4, 5)]:
            t1 = time.time()
            S_own = retrieve(D, D, excl_own, k_dba, n_qe)
            S_smp = retrieve(D, Q, np.zeros((len(Q), N), bool), k_dba, n_qe)
            for rule, K, T, h in rules:
                e_own = np.array([np.linalg.norm(positions(S_own[i], rule, K, T, h) - xydb[i]) for i in range(N)])
                e_smp = np.array([np.linalg.norm(positions(S_smp[i], rule, K, T, h) - xyq[i]) for i in range(len(Q))])
                best_all.append((e_own.mean(), np.median(e_own), (e_own > 25).mean(), e_smp.mean(),
                                 name, k_dba, n_qe, rule, K, T, h))
            print(f"  {name} dba{k_dba} qe{n_qe} done {time.time() - t1:.0f} s", flush=True)
    best_all.sort(key=lambda r: r[0])
    base = [r for r in best_all if r[4] == "dall" and r[5] == 0 and r[6] == 0 and r[7] == "mean" and r[8] == 10
            and r[9] == 0.1][0]
    L.append(f"\nreference (= submission_knn_mask rule: dall, no DBA/QE, mean K=10 T=0.1): LSO mean {base[0]:.2f}  "
             f"median {base[1]:.2f}  >25m {base[2]:.1%} | samples {base[3]:.2f}")
    L.append("\nbest 25 by LSO mean:\n  LSO mean  median  >25m  | samples | descriptor      dba qe  rule  K   T     h")
    for r in best_all[:25]:
        L.append(f"  {r[0]:7.2f} {r[1]:7.2f} {r[2]:5.1%} | {r[3]:7.2f} | {r[4]:15s} {r[5]:3d} {r[6]:2d}  {r[7]:4s} {r[8]:3d} "
                 f"{r[9]:5.2f} {r[10]:4.0f}")
    for name in sets:                                             # best per descriptor
        r = [x for x in best_all if x[4] == name][0]
        L.append(f"best for {name:15s}: LSO {r[0]:.2f} (median {r[1]:.2f}) samples {r[3]:.2f}  dba {r[5]} qe {r[6]} "
                 f"{r[7]} K {r[8]} T {r[9]} h {r[10]}")
    out = "\n".join(L); print(out)
    sfx = f"_{tag}" if tag else ""
    (HERE / f"retrieval_tune_out{sfx}.txt").write_text(out + "\n", encoding="utf-8")
    (ROOT / "report_materials" / "results" / f"retrieval_tune_out{sfx}.txt").write_text(out + "\n", encoding="utf-8")


def pd_read(p):
    import pandas as pd
    return pd.read_csv(p)


if __name__ == "__main__":
    main()
