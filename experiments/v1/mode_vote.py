"""Read-only experiment: remove large mismatches when turning retrieved photos into a position.

Candidates come from the knn_mask descriptor (samples: never-seen 3x3 cells removed; own photos: whole image).
  A  mean    : softmax-weighted mean of the top-10 photos (the 25.72 m leaderboard version, k=10, T=0.1)
  B  mode    : kernel density over the top-K photo positions (Vo et al., Revisiting IM2GPS); take the densest
               candidate and average only the candidates within h metres of it -> isolated wrong matches dropped
  C  region  : PIGEON-style hierarchy: D_all's 40-region head picks its top-R regions; only photos in those
               regions are candidates, then A
  D  B + C
K, T, h chosen on the 1080 own photos (leave-station-out); R = 3 and 5 fixed in advance (the head was trained
on the own photos, so C/D numbers on them are optimistic). 10 course samples evaluated once.
Output: v1/mode_vote_out.txt.   Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe mode_vote.py
"""
import importlib.util, itertools, math, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SUB = ROOT / "submission_knn_mask"
DB_CSV, SAMP = ROOT / "dataset_all" / "train.csv", ROOT / "5190 final template" / "train"
EXCL, R_EARTH = 2.5, 6371000.0
KS, TS, HS, RS = [10, 30, 50], [0.02, 0.05, 0.1, 0.3, 1.0], [5.0, 10.0, 15.0, 20.0], [3, 5]


# ---------------- numpy helpers ----------------
def cands(s, K, T, allowed=None):
    idx = np.arange(len(s)) if allowed is None else np.where(allowed)[0]
    top = idx[np.argsort(-s[idx])[:K]]
    w = np.exp((s[top] - s[top].max()) / T)
    return top, w / w.sum()


def mean_pos(xy, top, w):
    return w @ xy[top]


def mode_pos(xy, top, w, h):
    P = xy[top]
    d2 = ((P[:, None] - P[None]) ** 2).sum(-1)
    dens = (w[None] * np.exp(-d2 / (2 * h * h))).sum(1)
    j = int(np.argmax(dens))
    near = np.sqrt(d2[j]) <= h
    return (w[near] @ P[near]) / w[near].sum()
# ---------------- end helpers ----------------


def main():
    import pandas as pd
    import torch
    import torch.nn.functional as F

    spec = importlib.util.spec_from_file_location("knn_mask_sub", SUB / "model.py")
    mod = importlib.util.module_from_spec(spec); sys.modules["knn_mask_sub"] = mod; spec.loader.exec_module(mod)
    sub = mod.Model(SUB / "model.pt").eval(); net = sub.model; bb = net.backbone
    S = sub.cfg["scale_m"]; lat0, lon0 = sub.cfg["origin"]
    xydb = net.db_xy.numpy().astype(np.float64) * S
    cen = net.centers.numpy().astype(np.float64) * S
    region_db = np.argmin(((xydb[:, None] - cen[None]) ** 2).sum(-1), 1)

    @torch.no_grad()
    def run(paths, masked):
        F_, P_ = [], []
        for i in range(0, len(paths), 32):
            x = torch.stack([sub._prepare(p) for p in paths[i:i + 32]]).float()
            f4 = bb.features(x)
            g_full = bb.classifier(bb.avgpool(f4))
            P_.append(net.head(g_full).softmax(-1))
            if masked:
                keep = net.keep_cells(f4)
                a = (keep.float() @ net.area.flatten(1)).clamp(max=1).view(-1, 1, 7, 7)
                g = bb.classifier((f4 * a).sum((2, 3), keepdim=True) / a.sum((2, 3), keepdim=True))
            else:
                g = g_full
            F_.append(F.normalize(g.float(), dim=1))
            print(f"  {min(i + 32, len(paths))}/{len(paths)}", end="\r")
        print()
        return torch.cat(F_).numpy().astype(np.float64), torch.cat(P_).numpy().astype(np.float64)

    db = pd.read_csv(DB_CSV); sa = pd.read_csv(SAMP / "metadata.csv")
    print("own photos (1080)"); fdb, pdb = run([DB_CSV.parent / f for f in db.file_name], masked=False)
    print("samples (10)"); fq, pq = run([SAMP / f for f in sa.file_name], masked=True)
    xyq = np.stack([R_EARTH * np.radians(sa.Longitude - lon0) * math.cos(math.radians(lat0)),
                    R_EARTH * np.radians(sa.Latitude - lat0)], 1)
    D = np.linalg.norm(xydb[:, None] - xydb[None], axis=-1)
    sim = fdb @ fdb.T

    def evaluate(queries, how, K, T, h=None, R=None):
        out = []
        for s, p, truth, ok in queries:
            allowed = ok.copy()
            if R is not None:
                allowed &= np.isin(region_db, np.argsort(-p)[:R])
                if not allowed.any():
                    allowed = ok.copy()
            top, w = cands(s, K, T, allowed)
            pos = mean_pos(xydb, top, w) if how == "mean" else mode_pos(xydb, top, w, h)
            out.append(np.linalg.norm(pos - truth))
        return np.array(out)

    lso = [(sim[i], pdb[i], xydb[i], D[i] > EXCL) for i in range(len(xydb))]
    smp = [(fdb @ fq[i], pq[i], xyq[i], np.ones(len(xydb), bool)) for i in range(len(xyq))]

    lines = ["=== choosing on own photos (leave-station-out), mean error m ==="]
    a_lso = evaluate(lso, "mean", 10, 0.1)
    lines.append(f"A mean k=10 T=0.1                 {a_lso.mean():6.2f}")
    bestB = None
    for K, T, h in itertools.product(KS, TS, HS):
        e = evaluate(lso, "mode", K, T, h).mean()
        if bestB is None or e < bestB[0]:
            bestB = (e, K, T, h)
    lines.append(f"B mode best: K={bestB[1]} T={bestB[2]} h={bestB[3]}   {bestB[0]:6.2f}")
    _, K, T, h = bestB

    rows = {"A mean (leaderboard 25.72 m version)": evaluate(smp, "mean", 10, 0.1),
            f"B mode K={K} T={T} h={h:g}": evaluate(smp, "mode", K, T, h)}
    for R in RS:
        rows[f"C region top-{R} + mean"] = evaluate(smp, "mean", 10, 0.1, R=R)
        rows[f"D region top-{R} + mode"] = evaluate(smp, "mode", K, T, h, R=R)
        lines.append(f"(optimistic) C top-{R} on own photos {evaluate(lso, 'mean', 10, 0.1, R=R).mean():6.2f}   "
                     f"D top-{R} {evaluate(lso, 'mode', K, T, h, R=R).mean():6.2f}")
    lines.append("\n=== 10 course samples (evaluated once) ===")
    for k_, e in rows.items():
        lines.append(f"{k_:38s} mean {e.mean():6.2f}  median {np.median(e):6.2f}  max {e.max():6.1f}  >25m {(e > 25).sum()}")
    lines.append("\nper sample (m):  " + " | ".join(rows))
    for i, f in enumerate(sa.file_name):
        lines.append(f"{f:14s} " + "  ".join(f"{e[i]:7.1f}" for e in rows.values()))
    lines.append("\nCaveat: only 10 test images, 8 from one spot.")
    out = "\n".join(lines); print(out)
    (HERE / "mode_vote_out.txt").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
