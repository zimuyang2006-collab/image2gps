"""Step 2, user's idea ("third way"): every seen region is matched ON ITS OWN, then checked by GLOBAL RELATIONS.

Step 1 (unchanged from region_layout2.py): relative-novelty mask, regions never seen in the 1080 own photos are dropped.
Step 2, for each of the 30 shortlisted own photos (shortlist = region-masked whole-image descriptor, as before):
  a) every seen query cell (14x14 grid, PCA-128 local feature) searches the WHOLE candidate image independently:
     best position b1 (distance d1), second best d2 among positions NOT next to b1, ratio = d1/d2 (Lowe).
     No search window, no common shift / scale: each cell goes wherever it matches best.
  b) unique elements = cells with ratio < rho (clearly one place). Repeated elements (trash cans, windows) = the rest.
  c) relation check between unique elements: for each pair, is "who is left of whom" and "who is above whom" the same
     in the candidate as in the query? (only pairs >= 2 cells apart on that axis count; only order, not distance)
     consistency c_i = share of agreeing relations; unique elements with c_i < tau are dropped (twice, so the
     consistent set is computed against itself).
  d) repeated elements: of their 5 best positions, take the one most consistent with the kept unique elements;
     accepted if its consistency >= tau.
  e) candidate score = sum over accepted cells of  g * c  / (number of seen cells),  g = max(0, 1 - d / median d)
     (how much better than a typical place in that photo the match is).
Parameters rho in {0.7,0.8,0.9}, tau in {0.5,0.7,0.9} are LEARNED on the 100 own photos (leave-station-out),
by the mean error of "R top-3 medoid"; then applied once to the 10 samples. Full grid is printed for transparency.
Reported: A region-masked kNN (as before), R top-1, R top-3 medoid, RRF(A,R) top-1 / top-3 medoid.
Outputs: v1/region_relation_out.txt, report_materials/results/region_relation_out.txt (no figures)
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe region_relation.py
"""
import importlib.util, math, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUN = HERE / "runs" / "D_all"
DB_CSV, SAMP = ROOT / "dataset_all" / "train.csv", ROOT / "5190 final template" / "train"
FIG = ROOT / "report_materials" / "figures" / "region_layout"
R_EARTH, EXCL, G = 6371000.0, 2.5, 14
N_NORMAL, PCT, MIN_KEEP_FRAC = 100, 95, 0.25
SHORT, TOPK, K_KNN, T_KNN = 30, 3, 10, 0.1


def main():
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from PIL import Image, ImageOps, ImageDraw

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = importlib.util.spec_from_file_location("dall_model", RUN / "model.py")
    mod = importlib.util.module_from_spec(spec); sys.modules["dall_model"] = mod; spec.loader.exec_module(mod)
    m = mod.Model(RUN / "model.pt").eval(); m.model.to(dev)
    bb, (lat0, lon0) = m.model.backbone, m.cfg["origin"]

    @torch.no_grad()
    def extract(paths):
        L, F4, Gf = [], [], []
        for i in range(0, len(paths), 32):
            x = torch.stack([m._prepare(p) for p in paths[i:i + 32]]).float().to(dev)
            f2 = bb.features[:4](x); f3 = bb.features[4:6](f2); f4 = bb.features[6:](f3)
            f = torch.cat([F.adaptive_avg_pool2d(f2, G), f3], 1)
            f = F.avg_pool2d(f, 3, stride=1, padding=1, count_include_pad=False)
            L.append(f.flatten(2).transpose(1, 2).half()); F4.append(f4.half())
            Gf.append(F.normalize(bb.classifier(bb.avgpool(f4)).float(), dim=1))
            print(f"  {min(i + 32, len(paths))}/{len(paths)}", end="\r")
        print()
        return torch.cat(L), torch.cat(F4), torch.cat(Gf)

    @torch.no_grad()
    def nn_dist(q, bank, owner, excluded=None, chunk=8192):
        best = torch.full((q.shape[0],), float("inf"), device=dev)
        for j in range(0, bank.shape[0], chunk):
            d = torch.cdist(q.float(), bank[j:j + chunk].float())
            if excluded is not None:
                d[:, excluded[owner[j:j + chunk]]] = float("inf")
            best = torch.minimum(best, d.min(1).values)
        return best

    @torch.no_grad()
    def masked_desc(f4, seen14):
        w = F.avg_pool2d(seen14.float().view(1, 1, G, G), 2)[0]                 # 14x14 -> 7x7 weights
        pooled = (f4.float() * w).sum((1, 2), keepdim=True) / w.sum().clamp_min(1e-6)
        return F.normalize(bb.classifier(pooled.unsqueeze(0)).float(), dim=1)[0]

    db = pd.read_csv(DB_CSV); sa = pd.read_csv(SAMP / "metadata.csv")
    xy = np.stack([R_EARTH * np.radians(db.Longitude - lon0) * math.cos(math.radians(lat0)),
                   R_EARTH * np.radians(db.Latitude - lat0)], 1)
    xyq = np.stack([R_EARTH * np.radians(sa.Longitude - lon0) * math.cos(math.radians(lat0)),
                    R_EARTH * np.radians(sa.Latitude - lat0)], 1)
    print("own photos (1080)"); Ldb, F4db, Gdb = extract([DB_CSV.parent / f for f in db.file_name])
    print("samples (10)"); Lq, F4q, Gq = extract([SAMP / f for f in sa.file_name])
    N = Ldb.shape[0]
    # PCA to 128-d on a random subset of own-photo locations (what a submission can store)
    sub = Ldb.reshape(-1, Ldb.shape[-1])[torch.randperm(Ldb.shape[0] * G * G, generator=torch.Generator().manual_seed(0))[:60000].to(dev)].float()
    mu = sub.mean(0)
    _, _, V = torch.linalg.svd(sub - mu, full_matrices=False)
    P = V[:128].T.contiguous()
    proj = lambda t: ((t.float() - mu) @ P).half()
    Ldb = proj(Ldb); Lq = proj(Lq)
    bank = Ldb.reshape(-1, Ldb.shape[-1]); owner = torch.arange(N, device=dev).repeat_interleave(G * G)
    Dxy = np.linalg.norm(xy[:, None] - xy[None], axis=-1)

    # normal reference for RELATIVE novelty
    print("normal reference (100 own photos)")
    norm_idx = np.random.RandomState(0).choice(N, N_NORMAL, replace=False)
    r_norm, s_cache = [], {}
    for k, i in enumerate(norm_idx):
        exc = torch.tensor(Dxy[i] <= EXCL, device=dev)
        s = nn_dist(Ldb[i], bank, owner, exc); s_cache[i] = (s, exc)
        r_norm.append((s - s.median()).cpu())
        print(f"  {k + 1}/{N_NORMAL}", end="\r")
    print()
    thr = float(np.percentile(torch.cat(r_norm).numpy(), PCT))

    def seen_mask(s):
        r = s - s.median()
        seen = r <= thr
        if seen.float().mean() < MIN_KEEP_FRAC:
            seen = torch.zeros_like(seen); seen[torch.argsort(r)[:int(MIN_KEEP_FRAC * G * G)]] = True
        return seen, r

    def medoid(c):
        P_ = xy[c]
        return c[int(np.argmin(np.linalg.norm(P_[:, None] - P_[None], axis=-1).sum(1)))]

    # ---------- step 2: every seen cell matched on its own, then checked by relations ----------
    gi = torch.arange(G * G, device=dev)
    PY, PX = gi // G, gi % G
    NEAR = ((PY[:, None] - PY[None]).abs() <= 1) & ((PX[:, None] - PX[None]).abs() <= 1)
    RHOS, TAUS, MREP = [0.7, 0.8, 0.9], [0.5, 0.7, 0.9], 5

    @torch.no_grad()
    def cell_matches(qf, seen, cf):
        idx = torch.nonzero(seen).flatten()
        d = torch.cdist(qf[idx].float(), cf.float())                          # [n,196] whole candidate image
        d1, b1 = d.min(1)
        d2 = d.masked_fill(NEAR[b1], float("inf")).min(1).values              # best place NOT next to the best one
        med = d.median(1).values
        dm, pm = d.topk(MREP, dim=1, largest=False)
        c = lambda t: t.cpu().numpy()
        return dict(qy=c(PY[idx]), qx=c(PX[idx]), ratio=c(d1 / d2.clamp_min(1e-6)), med=c(med),
                    my=c(PY[pm]), mx=c(PX[pm]), dm=c(dm))

    def agree(ya, xa, mya, mxa, yb, xb, myb, mxb):
        qdx = xb[None] - xa[:, None]; mdx = mxb[None] - mxa[:, None]
        qdy = yb[None] - ya[:, None]; mdy = myb[None] - mya[:, None]
        vh, vv = np.abs(qdx) >= 2, np.abs(qdy) >= 2
        ok = (vh & (qdx * mdx > 0)).astype(float) + (vv & (qdy * mdy > 0))
        return ok.sum(1), (vh.astype(float) + vv).sum(1)

    def consistency(ok, va):
        return np.where(va > 0, ok / np.maximum(va, 1), 0.0)

    def relation_score(cm, rho, tau):
        n = len(cm["ratio"])
        anc = np.nonzero(cm["ratio"] < rho)[0]
        if len(anc) < 3:
            return 0.0, len(anc), 0
        y, x, my, mx = cm["qy"][anc], cm["qx"][anc], cm["my"][anc, 0], cm["mx"][anc, 0]
        keep = np.ones(len(anc), bool)
        for _ in range(2):
            c = consistency(*agree(y, x, my, mx, y[keep], x[keep], my[keep], mx[keep]))
            keep = c >= tau
            if keep.sum() < 2:
                return 0.0, len(anc), 0
        g = np.maximum(0, 1 - cm["dm"][anc, 0] / cm["med"][anc])
        score = (g[keep] * c[keep]).sum(); acc = int(keep.sum())
        rep = np.setdiff1d(np.arange(n), anc)
        if len(rep):
            M = cm["my"].shape[1]
            ry, rx = np.repeat(cm["qy"][rep], M), np.repeat(cm["qx"][rep], M)
            cr = consistency(*agree(ry, rx, cm["my"][rep].ravel(), cm["mx"][rep].ravel(),
                                    y[keep], x[keep], my[keep], mx[keep])).reshape(len(rep), M)
            sel = np.argmax(cr - 1e-3 * np.arange(M)[None], 1)                 # most consistent, then the closer match
            cs = cr[np.arange(len(rep)), sel]
            gs = np.maximum(0, 1 - cm["dm"][rep, sel] / cm["med"][rep])
            ok = cs >= tau
            score += (gs[ok] * cs[ok]).sum(); acc += int(ok.sum())
        return score / n, len(anc), acc

    def shortlist(f4, seen, allowed):
        al = torch.tensor(allowed, device=dev)
        s = (Gdb @ masked_desc(f4, seen)).masked_fill(~al, -1e9).cpu().numpy()
        orderA = np.argsort(-s)
        top = orderA[:K_KNN]; w = np.exp((s[top] - s[top].max()) / T_KNN); w /= w.sum()
        return orderA, w @ xy[top]

    def decide(orderA, posA, cms, rho, tau):
        sl = orderA[:SHORT]
        st = [relation_score(cm, rho, tau) for cm in cms]
        sc = np.array([t[0] for t in st])
        orderR = sl[np.argsort(-sc, kind="stable")]
        rA = np.arange(1, SHORT + 1); rR = np.empty(SHORT, int); rR[np.argsort(-sc, kind="stable")] = np.arange(1, SHORT + 1)
        orderF = sl[np.argsort(-(1.0 / (60 + rA) + 1.0 / (60 + rR)), kind="stable")]
        out = {"A region-masked kNN (k10)": (posA, orderA),
               "R top-1": (xy[orderR[0]], orderR), "R top-3 medoid": (xy[medoid(orderR[:3])], orderR),
               "RRF(A,R) top-1": (xy[orderF[0]], orderF), "RRF(A,R) top-3 medoid": (xy[medoid(orderF[:3])], orderF)}
        diag = (np.mean([t[1] for t in st]), np.mean([t[2] for t in st]))
        return out, diag

    # precompute cell matches for every (query, shortlisted candidate)
    queries = []                                                              # (kind, i, true xy, orderA, posA, cms)
    for i, f in enumerate(sa.file_name):
        s = nn_dist(Lq[i], bank, owner); seen, _ = seen_mask(s)
        orderA, posA = shortlist(F4q[i], seen, np.ones(N, bool))
        queries.append(("sample", i, xyq[i], orderA, posA, [cell_matches(Lq[i], seen, Ldb[c]) for c in orderA[:SHORT]]))
        print(f"  sample {i + 1}/10 matched", end="\r")
    print()
    for k, i in enumerate(norm_idx):
        s, exc = s_cache[i]; seen, _ = seen_mask(s)
        orderA, posA = shortlist(F4db[i], seen, ~(Dxy[i] <= EXCL))
        queries.append(("own", i, xy[i], orderA, posA, [cell_matches(Ldb[i], seen, Ldb[c]) for c in orderA[:SHORT]]))
        print(f"  own {k + 1}/{N_NORMAL} matched", end="\r")
    print()

    def evaluate(rho, tau):
        res, ranks, diags = {"sample": {}, "own": {}}, {}, []
        for kind, i, true, orderA, posA, cms in queries:
            out, dg = decide(orderA, posA, cms, rho, tau)
            if kind == "sample":
                diags.append(dg)
            for name, (pos, order) in out.items():
                res[kind].setdefault(name, []).append(np.linalg.norm(pos - true))
                if kind == "sample":
                    d = np.linalg.norm(xy[order[:SHORT]] - true, axis=1)
                    ranks.setdefault(name, []).append(int(np.argmax(d < 10)) + 1 if (d < 10).any() else -1)
        return res, ranks, diags

    grid = {}
    for rho in RHOS:
        for tau in TAUS:
            grid[(rho, tau)] = evaluate(rho, tau)
            print(f"  grid rho={rho} tau={tau} done")
    key = "R top-3 medoid"
    best = min(grid, key=lambda p: np.mean(grid[p][0]["own"][key]))           # learned on own photos only
    res, ranks, diags = grid[best]

    base = np.array([33.8, 2.5, 2.4, 12.2, 8.0, 4.6, 20.4, 5.5, 18.1, 2.5])   # knn_mask self-test (metadata order)
    L = [f"relative-novelty threshold (p{PCT} of normal) = {thr:.3f}",
         f"learned on 100 own photos (LSO) by mean of '{key}':  rho = {best[0]}, tau = {best[1]}",
         "\n=== 10 course samples (learned parameters) ===",
         f"{'submission knn_mask (leaderboard 25.72 m)':40s} mean {base.mean():6.2f}  median {np.median(base):6.2f}  >25m {(base > 25).sum()}"]
    for name, e in res["sample"].items():
        e = np.array(e); L.append(f"{name:40s} mean {e.mean():6.2f}  median {np.median(e):6.2f}  >25m {(e > 25).sum()}")
    L.append("\nper sample: error m [rank of first photo within 10 m]   | unique cells / accepted cells (avg over 30 candidates)")
    L.append(f"{'':14s} {'knn_mask':>9s} " + " ".join(f"{n[:24]:>26s}" for n in res["sample"]))
    for i, f in enumerate(sa.file_name):
        L.append(f"{f:14s} {base[i]:9.1f} " + " ".join(f"{res['sample'][n][i]:18.1f} [{ranks[n][i]:3d}]  " for n in res["sample"])
                 + f" | {diags[i][0]:5.1f} / {diags[i][1]:5.1f}")
    L.append("\n=== 100 own photos, leave-station-out (learned parameters) ===")
    for name, e in res["own"].items():
        e = np.array(e); L.append(f"{name:40s} mean {e.mean():6.2f}  median {np.median(e):6.2f}")
    L.append(f"\n=== full grid, '{key}' mean m (own LSO used to choose; sample column shown only for transparency) ===")
    L.append(f"{'rho':>5s} {'tau':>5s} {'own LSO':>9s} {'samples':>9s} {'RRF top-3 own':>14s} {'RRF top-3 samples':>18s}")
    for (rho, tau), (r_, _, _) in grid.items():
        L.append(f"{rho:5.2f} {tau:5.2f} {np.mean(r_['own'][key]):9.2f} {np.mean(r_['sample'][key]):9.2f} "
                 f"{np.mean(r_['own']['RRF(A,R) top-3 medoid']):14.2f} {np.mean(r_['sample']['RRF(A,R) top-3 medoid']):18.2f}")
    L.append("\nCaveat: only 10 test images, 8 from one spot. Shortlist 30, PCA-128 local features, 5 positions per repeated element.")
    out = "\n".join(L); print(out)
    (HERE / "region_relation_out.txt").write_text(out + "\n", encoding="utf-8")
    (ROOT / "report_materials" / "results" / "region_relation_out.txt").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
