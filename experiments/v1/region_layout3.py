"""Step 2, version 3: layout check allows ONE common similarity transform (3 scales x shifts +-4 locations)
instead of a shift of +-2 only, so photos taken a few metres away (object bigger/smaller, shifted) can still align.
Everything else as region_layout2.py (PCA-128 local features, relative novelty, robust final decisions).

Previous docstring:
Step 2 follow-up: same as region_layout.py, but robust final decisions and PCA-128 local features (submission-sized).

Changes vs region_layout.py: local features projected to 128-d by PCA on the own photos (fp16), and the final position
from the re-ranked shortlist is taken in robust ways instead of the mean of the top-3:
  L top-1, L top-3 medoid (the one closest to the other two), RRF(A rank, L rank) top-1 / top-3 medoid.
Original docstring of region_layout.py follows.


Step 1  regions never seen (PatchCore-style, no learning):
  local feature at each of 14x14 locations = D_all stage2 (pooled to 14x14) + stage3, 3x3-neighbourhood averaged (576-d).
  s = Euclidean distance to the nearest location of the 1080 own photos (memory bank).
  RELATIVE novelty r = s - median(s over this image)  -> removes the global season / lighting offset of the image.
  A location is "never seen" if r > p95 of r for normal own photos (own station removed). At least 25 % kept.
Step 2  match only what was seen, by GLOBAL LAYOUT (relations, not single elements):
  shortlist = top-30 own photos by a whole-image stage4 descriptor pooled over the seen area only.
  layout score of a candidate = min over one common shift (dy,dx in -2..2) of the mean, over seen query locations,
  of the distance to the candidate's local feature at the shifted position (+-1 location tolerance).
  All elements must agree on ONE displacement, so a single matching trash can is not enough.
  prediction = mean position of the 3 best candidates by layout score.
Reported on the 10 course samples (+ 100 own photos leave-station-out as a sanity check):
  A  region-masked whole-image kNN (k=10, T=0.1)        -> effect of step 1 alone
  B  layout re-rank, no region mask                      -> effect of step 2 alone
  C  region mask + layout re-rank                        -> step 1 + step 2
Reference: submission knn_mask = 11.01 m on the samples (leaderboard 25.72 m).
Outputs: v1/region_layout3_out.txt, report_materials/results/region_layout3_out.txt (no figures)
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe region_layout3.py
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
SHORT, SHIFT, TOPK, K_KNN, T_KNN = 30, 4, 3, 10, 0.1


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

    # similarity transforms query -> candidate: x_c = a * x_q + t   (normalised coordinates in [-1, 1])
    ii, jj = np.meshgrid(np.arange(G), np.arange(G), indexing="ij"); ii, jj = ii.ravel(), jj.ravel()
    SCALES = [0.8, 1.0, 1.25]                       # query object size / candidate object size
    STEP = 2.0 / G
    tf = [(1.0 / s, dy * STEP, dx * STEP) for s in SCALES for dy in range(-SHIFT, SHIFT + 1) for dx in range(-SHIFT, SHIFT + 1)]
    lin = (torch.arange(G, device=dev).float() + 0.5) * STEP - 1.0
    gy, gx = torch.meshgrid(lin, lin, indexing="ij")
    grids = torch.stack([torch.stack([a * gx + tx, a * gy + ty], -1) for a, ty, tx in tf])      # [T,G,G,2] (x,y)
    valid_all = ((grids.abs() <= 1.0).all(-1)).flatten(1)                                         # [T,196]

    @torch.no_grad()
    def layout_dist(qf, seen, cf):
        """qf [196,C], seen [196] bool, cf [196,C] -> best mean distance over all transforms (+-1 tolerance)."""
        idx = torch.nonzero(seen).flatten()
        Tn = grids.shape[0]
        cmap = cf.float().T.reshape(1, -1, G, G).expand(Tn, -1, -1, -1)
        W = F.grid_sample(cmap, grids, mode="bilinear", padding_mode="border", align_corners=False)   # [T,C,G,G]
        W = W.flatten(2).transpose(1, 2)                                                               # [T,196,C]
        d = torch.cdist(qf[idx].float().unsqueeze(0).expand(Tn, -1, -1), W)                            # [T,n,196]
        d = d.reshape(Tn * len(idx), 1, G, G)
        dmin = -F.max_pool2d(-d, 3, stride=1, padding=1).reshape(Tn, len(idx), G * G)
        own = dmin[:, torch.arange(len(idx), device=dev), idx]                                          # [T,n] at own position
        val = valid_all[:, idx]
        cnt = val.sum(1)
        mean = (own * val).sum(1) / cnt.clamp_min(1)
        mean[cnt < max(4, len(idx) // 2)] = float("inf")
        return mean.min().item()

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

    def predict(lf, f4, g, seen, allowed):
        """returns dict method -> (position, ranked candidate indices)"""
        out = {}
        al = torch.tensor(allowed, device=dev)
        s = (Gdb @ masked_desc(f4, seen)).masked_fill(~al, -1e9).cpu().numpy()
        orderA = np.argsort(-s)
        top = orderA[:K_KNN]; w = np.exp((s[top] - s[top].max()) / T_KNN); w /= w.sum()
        out["A region-masked kNN (k10)"] = (w @ xy[top], orderA)
        sl = orderA[:SHORT]
        ld = np.array([layout_dist(lf, seen, Ldb[c]) for c in sl])
        orderL = sl[np.argsort(ld)]
        out["L top-1"] = (xy[orderL[0]], orderL)
        out["L top-3 medoid"] = (xy[medoid(orderL[:3])], orderL)
        rA = np.arange(1, SHORT + 1); rL = np.empty(SHORT, int); rL[np.argsort(ld)] = np.arange(1, SHORT + 1)
        orderR = sl[np.argsort(-(1.0 / (60 + rA) + 1.0 / (60 + rL)))]
        out["RRF(A,L) top-1"] = (xy[orderR[0]], orderR)
        out["RRF(A,L) top-3 medoid"] = (xy[medoid(orderR[:3])], orderR)
        return out

    res, ranks, kept = {}, {}, []
    for i, f in enumerate(sa.file_name):
        s = nn_dist(Lq[i], bank, owner)
        seen, r = seen_mask(s); kept.append(seen.float().mean().item())
        for name, (pos, order) in predict(Lq[i], F4q[i], Gq[i], seen, np.ones(N, bool)).items():
            res.setdefault(name, []).append(np.linalg.norm(pos - xyq[i]))
            d = np.linalg.norm(xy[order[:SHORT]] - xyq[i], axis=1)
            ranks.setdefault(name, []).append(int(np.argmax(d < 10)) + 1 if (d < 10).any() else -1)
        print(f"  sample {i + 1}/10 done", end="\r")
    print()

    # sanity check on own photos (leave-station-out): does any variant hurt normal images?
    own = {}
    for k, i in enumerate(norm_idx):
        s, exc = s_cache[i]
        seen, _ = seen_mask(s)
        for name, (pos, _) in predict(Ldb[i], F4db[i], Gdb[i], seen, ~(Dxy[i] <= EXCL)).items():
            own.setdefault(name, []).append(np.linalg.norm(pos - xy[i]))
        print(f"  own {k + 1}/{N_NORMAL}", end="\r")
    print()

    base = np.array([33.8, 2.5, 2.4, 12.2, 8.0, 4.6, 20.4, 5.5, 18.1, 2.5])   # knn_mask self-test (metadata order)
    L = [f"relative-novelty threshold (p{PCT} of normal) = {thr:.3f}; share of locations kept as seen per sample: "
         + ", ".join(f"{v:.2f}" for v in kept),
         "\n=== 10 course samples (parameters fixed in advance) ===",
         f"{'submission knn_mask (leaderboard 25.72 m)':40s} mean {base.mean():6.2f}  median {np.median(base):6.2f}  >25m {(base > 25).sum()}"]
    for name, e in res.items():
        e = np.array(e); L.append(f"{name:40s} mean {e.mean():6.2f}  median {np.median(e):6.2f}  >25m {(e > 25).sum()}")
    L.append("\nper sample: error m [rank of first photo within 10 m]")
    L.append(f"{'':14s} {'knn_mask':>9s} " + " ".join(f"{n[:24]:>26s}" for n in res))
    for i, f in enumerate(sa.file_name):
        L.append(f"{f:14s} {base[i]:9.1f} " + " ".join(f"{res[n][i]:18.1f} [{ranks[n][i]:3d}]  " for n in res))
    L.append("\n=== sanity: 100 own photos, leave-station-out (no season change here) ===")
    for name, e in own.items():
        e = np.array(e); L.append(f"{name:40s} mean {e.mean():6.2f}  median {np.median(e):6.2f}")
    L.append("\nCaveat: only 10 test images, 8 from one spot. Defaults: shortlist 30, scales 0.8/1/1.25, shifts +-4, tolerance +-1, PCA-128 local features. Final rules fixed before running.")
    out = "\n".join(L); print(out)
    (HERE / "region_layout3_out.txt").write_text(out + "\n", encoding="utf-8")
    rp = ROOT / "report_materials" / "results" / "region_layout3_out.txt"
    if not rp.exists():
        rp.write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
