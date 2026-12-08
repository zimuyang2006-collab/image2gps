"""Read-only: re-rank the top-30 candidates with two complementary scores.

Shortlist: top-30 own photos by the knn_mask descriptor (samples: never-seen 3x3 cells removed; own photos:
whole image). Scores of every candidate, z-normalised inside the shortlist:
  g = whole-image (masked) cosine similarity
  c = 3x3 cell-to-cell score: mean over the query's KEPT cells of the best similarity among the candidate's
      cells at neighbouring positions
combined = z(g) + lambda * z(c); the top-k candidates by combined score are averaged with weights
exp((combined - max) / T). Option "center": subtract the mean own-photo feature before cosine (standard in retrieval).
lambda, k, T, center chosen on the 1080 own photos (leave-station-out, 2.5 m); 10 course samples evaluated once.
Output: v1/rerank_out.txt.   Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe rerank.py
"""
import importlib.util, itertools, math, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import patch_vote_all as PA

SHORT, EXCL, GRID, PCT, MIN_KEEP = 30, 2.5, (3, 3), 5, 2
LAMS, KS, TS = [0.0, 0.5, 1.0, 2.0, 4.0], [1, 3, 5, 10], [0.25, 0.5, 1.0]


def cell_best_sub(q, db, mask):
    """q [Pq,C] (only the KEPT query cells), db [N,P,C], mask [Pq,P] -> best[pq,n] over neighbouring cells of photo n."""
    N, P, Cd = db.shape
    s = (q @ db.reshape(-1, Cd).T).reshape(len(q), N, P)
    s = np.where(mask[:, None, :], s, -np.inf)
    return s.max(-1)


def znorm(v):
    return (v - v.mean()) / (v.std() + 1e-9)


def position(xy, cand, comb, k, T):
    o = np.argsort(-comb)[:k]
    w = np.exp((comb[o] - comb[o].max()) / T); w /= w.sum()
    return w @ xy[cand[o]], cand[o]


def main():
    import pandas as pd
    import torch
    import torch.nn.functional as F

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = importlib.util.spec_from_file_location("dall_model", PA.MODEL_DIR / "model.py")
    mod = importlib.util.module_from_spec(spec); sys.modules["dall_model"] = mod; spec.loader.exec_module(mod)
    m = mod.Model(PA.MODEL_DIR / "model.pt").eval(); m.model.to(dev)
    bb, origin = m.model.backbone, m.cfg["origin"]

    @torch.no_grad()
    def extract(paths):
        G, C, F4 = [], [], []
        for i in range(0, len(paths), 32):
            x = torch.stack([m._prepare(p) for p in paths[i:i + 32]]).float().to(dev)
            f4 = bb.features(x)
            G.append(bb.classifier(bb.avgpool(f4)).cpu()); F4.append(f4.cpu())
            C.append(F.adaptive_avg_pool2d(f4, GRID).flatten(2).transpose(1, 2).cpu())
            print(f"  {min(i + 32, len(paths))}/{len(paths)}", end="\r")
        print()
        return torch.cat(G), torch.cat(C), torch.cat(F4)

    db_df = pd.read_csv(PA.DB_CSV); sa = pd.read_csv(PA.SAMP / "metadata.csv")
    xydb = PA.to_xy(db_df.Latitude, db_df.Longitude, origin); xyq = PA.to_xy(sa.Latitude, sa.Longitude, origin)
    print("database (1080)"); Gd, Cd, _ = extract([PA.DB_CSV.parent / f for f in db_df.file_name])
    print("samples (10)"); Gq, Cq, F4q = extract([PA.SAMP / f for f in sa.file_name])
    D = np.linalg.norm(xydb[:, None] - xydb[None], axis=-1)
    mask = PA.neighbour_mask(*GRID)
    area = None

    # never-seen rejection for the samples exactly as in the submission (uncentered features, floor p5)
    nrm = lambda t: F.normalize(t, dim=-1).numpy().astype(np.float64)
    cd0, cq0 = nrm(Cd), nrm(Cq)
    s1n = np.concatenate([PA.cell_best(cd0[i], cd0[D[i] > EXCL], mask).max(1) for i in range(len(xydb))])
    floor = np.percentile(s1n, PCT)
    import novelty_vote2 as NV
    area = NV.cell_area(*GRID)
    keeps, gq_masked_raw = [], []
    with torch.no_grad():
        for i in range(len(xyq)):
            s1 = PA.cell_best(cq0[i], cd0, mask).max(1)
            keep = NV.keep_floor(s1, floor); keeps.append(keep)
            a = torch.tensor(np.clip(area[keep].sum(0), 0, 1), dtype=F4q.dtype)
            pooled = (F4q[i] * a).sum((1, 2), keepdim=True) / a.sum()
            gq_masked_raw.append(bb.classifier(pooled.unsqueeze(0).to(dev)).cpu()[0])
    gq_masked_raw = torch.stack(gq_masked_raw)

    def feats(center):
        g_d, g_q, c_d, c_q = Gd.clone(), gq_masked_raw.clone(), Cd.clone(), Cq.clone()
        if center:
            mg = F.normalize(Gd, dim=1).mean(0); mc = F.normalize(Cd, dim=-1).reshape(-1, Cd.shape[-1]).mean(0)
            g_d = F.normalize(Gd, dim=1) - mg; g_q = F.normalize(g_q, dim=1) - mg
            c_d = F.normalize(Cd, dim=-1) - mc; c_q = F.normalize(Cq, dim=-1) - mc
        return nrm(g_d), nrm(g_q), nrm(c_d), nrm(c_q)

    def scores(g, c, gdb, cdb, allowed, keep):
        idx = np.where(allowed)[0]
        s = gdb[idx] @ g
        sl = idx[np.argsort(-s)[:SHORT]]
        sg = gdb[sl] @ g
        sc = cell_best_sub(c[keep], cdb[sl], mask[keep]).mean(0)
        return sl, znorm(sg), znorm(sc)

    lines = [f"never-seen floor (p{PCT}) = {floor:.3f}", "=== choosing on own photos (leave-station-out): best settings ==="]
    best, cache = None, {}
    for center in (False, True):
        gdb, _, cdb, _ = feats(center)
        allk = np.ones(GRID[0] * GRID[1], bool)
        cache[center] = [scores(gdb[i], cdb[i], gdb, cdb, D[i] > EXCL, allk) for i in range(len(xydb))]
        for lam, k, T in itertools.product(LAMS, KS, TS):
            e = np.mean([np.linalg.norm(position(xydb, sl, zg + lam * zc, k, T)[0] - xydb[i])
                         for i, (sl, zg, zc) in enumerate(cache[center])])
            if best is None or e < best[0]:
                best = (e, center, lam, k, T)
        lam0 = min(((np.mean([np.linalg.norm(position(xydb, sl, zg, k, T)[0] - xydb[i])
                              for i, (sl, zg, zc) in enumerate(cache[center])]), k, T)
                    for k, T in itertools.product(KS, TS)))
        lines.append(f"center={center}: best with lambda=0 (global only): {lam0[0]:.2f} m (k={lam0[1]}, T={lam0[2]})")
    e_b, center, lam, k, T = best
    lines.append(f"CHOSEN: center={center} lambda={lam} k={k} T={T}  -> own photos {e_b:.2f} m")

    gdb, gq, cdb, cq = feats(center)
    def run_samples(lam_, k_, T_):
        errs, ranks = [], []
        for i in range(len(xyq)):
            sl, zg, zc = scores(gq[i], cq[i], gdb, cdb, np.ones(len(xydb), bool), keeps[i])
            comb = zg + lam_ * zc
            pos, _ = position(xydb, sl, comb, k_, T_)
            errs.append(np.linalg.norm(pos - xyq[i]))
            order = sl[np.argsort(-comb)]; d = np.linalg.norm(xydb[order] - xyq[i], axis=1)
            ranks.append(int(np.argmax(d < 10)) + 1 if (d < 10).any() else -1)
        return np.array(errs), ranks
    rows = {"submission knn_mask (leaderboard 25.72 m)": (None, None)}
    rows[f"chosen: lambda={lam} k={k} T={T} center={center}"] = run_samples(lam, k, T)
    rows[f"same k,T but lambda=0 (no cell score)"] = run_samples(0.0, k, T)
    lines.append("\n=== 10 course samples (evaluated once) ===")
    base = np.array([33.8, 2.5, 2.4, 12.2, 8.0, 4.6, 20.4, 5.5, 18.1, 2.5])   # knn_mask self-test, same order as metadata.csv
    lines.append(f"{'submission knn_mask (leaderboard 25.72 m)':45s} mean {base.mean():6.2f}  median {np.median(base):6.2f}  >25m {(base > 25).sum()}")
    for name, (e, r) in list(rows.items())[1:]:
        lines.append(f"{name:45s} mean {e.mean():6.2f}  median {np.median(e):6.2f}  >25m {(e > 25).sum()}")
    lines.append("\nper sample: error m [rank of first photo within 10 m inside the re-ranked shortlist of 30]")
    for i, f in enumerate(sa.file_name):
        lines.append(f"{f:14s} knn_mask {base[i]:6.1f}  | " +
                     " | ".join(f"{e[i]:6.1f} [{r[i]:3d}]" for (e, r) in list(rows.values())[1:]))
    lines.append("\nCaveat: only 10 test images, 8 from one spot. All settings were chosen on own photos only.")
    out = "\n".join(lines); print(out)
    (HERE / "rerank_out.txt").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
