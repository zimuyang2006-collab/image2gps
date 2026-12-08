"""Read-only: per-test-image decisions, nothing learned on the own photos.

Shortlist: top-30 own photos by the knn_mask descriptor (never-seen 3x3 cells of the TEST image removed).
Two rankings of the shortlist for each test image:
  G = whole-image (masked) similarity,  C = 3x3 cell-to-cell score using only the test image's kept cells.
Label-free rules (decided before looking at results; final position = mean of the top-3 photos):
  RRF   : reciprocal rank fusion, score = 1/(60 + rank_G) + 1/(60 + rank_C)   (Cormack et al. 2009, k = 60)
  agree : for THIS image, use the ranking whose top-5 photos are geographically tighter (smaller spread)
Also shown: G alone and C alone with the same top-3 rule, and top-1 versions (information only).
Model D_all, database 1080 own photos, test = 10 course samples. Nothing is trained or modified.
Output: v1/fuse_out.txt.   Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe fuse.py
"""
import importlib.util, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import patch_vote_all as PA
import novelty_vote2 as NV

SHORT, EXCL, GRID, PCT, RRF_K, TOP = 30, 2.5, (3, 3), 5, 60, 3


# ---------------- numpy helpers ----------------
def cell_best_sub(q, db, mask):
    N, P, Cd = db.shape
    s = (q @ db.reshape(-1, Cd).T).reshape(len(q), N, P)
    return np.where(mask[:, None, :], s, -np.inf).max(-1)


def ranks(score):
    r = np.empty(len(score), int); r[np.argsort(-score)] = np.arange(1, len(score) + 1)
    return r


def spread(xy):
    return np.linalg.norm(xy - xy.mean(0), axis=1).mean()


def decide(sl, sg, sc, xydb, top=TOP):
    rG, rC = ranks(sg), ranks(sc)
    out = {}
    out["G only"] = sl[np.argsort(rG)]
    out["C only"] = sl[np.argsort(rC)]
    out["RRF"] = sl[np.argsort(-(1.0 / (RRF_K + rG) + 1.0 / (RRF_K + rC)))]
    out["agree"] = out["G only"] if spread(xydb[out["G only"][:5]]) <= spread(xydb[out["C only"][:5]]) else out["C only"]
    return {k: (xydb[v[:top]].mean(0), xydb[v[0]], v) for k, v in out.items()}
# ---------------- end helpers ----------------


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
            G.append(F.normalize(bb.classifier(bb.avgpool(f4)), dim=1).cpu()); F4.append(f4.cpu())
            C.append(F.normalize(F.adaptive_avg_pool2d(f4, GRID).flatten(2).transpose(1, 2), dim=-1).cpu())
            print(f"  {min(i + 32, len(paths))}/{len(paths)}", end="\r")
        print()
        return torch.cat(G), torch.cat(C), torch.cat(F4)

    db_df = pd.read_csv(PA.DB_CSV); sa = pd.read_csv(PA.SAMP / "metadata.csv")
    xydb = PA.to_xy(db_df.Latitude, db_df.Longitude, origin); xyq = PA.to_xy(sa.Latitude, sa.Longitude, origin)
    print("database (1080)"); Gd, Cd, _ = extract([PA.DB_CSV.parent / f for f in db_df.file_name])
    print("samples (10)"); Gq, Cq, F4q = extract([PA.SAMP / f for f in sa.file_name])
    gdb, cdb, cq = [t.numpy().astype(np.float64) for t in (Gd, Cd, Cq)]
    D = np.linalg.norm(xydb[:, None] - xydb[None], axis=-1)
    mask = PA.neighbour_mask(*GRID); area = NV.cell_area(*GRID)
    floor = np.percentile(np.concatenate([PA.cell_best(cdb[i], cdb[D[i] > EXCL], mask).max(1) for i in range(len(xydb))]), PCT)

    res = {}
    with torch.no_grad():
        for i in range(len(xyq)):
            keep = NV.keep_floor(PA.cell_best(cq[i], cdb, mask).max(1), floor)
            a = torch.tensor(np.clip(area[keep].sum(0), 0, 1), dtype=F4q.dtype)
            g = F.normalize(bb.classifier(((F4q[i] * a).sum((1, 2), keepdim=True) / a.sum()).unsqueeze(0).to(dev)).cpu(), dim=1)[0].numpy()
            s = gdb @ g; sl = np.argsort(-s)[:SHORT]
            sg = s[sl]; sc = cell_best_sub(cq[i][keep], cdb[sl], mask[keep]).mean(0)
            for name, (p3, p1, order) in decide(sl, sg, sc, xydb).items():
                d = np.linalg.norm(xydb[order] - xyq[i], axis=1)
                r10 = int(np.argmax(d < 10)) + 1 if (d < 10).any() else -1
                res.setdefault(name, []).append((np.linalg.norm(p3 - xyq[i]), np.linalg.norm(p1 - xyq[i]), r10))

    base = np.array([33.8, 2.5, 2.4, 12.2, 8.0, 4.6, 20.4, 5.5, 18.1, 2.5])   # knn_mask self-test, metadata order
    lines = [f"never-seen floor (p{PCT}) = {floor:.3f};  final position = mean of top-{TOP} (fixed in advance)",
             "\n=== 10 course samples ===",
             f"{'submission knn_mask (leaderboard 25.72 m)':42s} mean {base.mean():6.2f}  median {np.median(base):6.2f}  >25m {(base > 25).sum()}"]
    for name, v in res.items():
        e3 = np.array([x[0] for x in v]); e1 = np.array([x[1] for x in v])
        lines.append(f"{name + ' (top-3)':42s} mean {e3.mean():6.2f}  median {np.median(e3):6.2f}  >25m {(e3 > 25).sum()}"
                     f"     [top-1 only: mean {e1.mean():6.2f}]")
    lines.append("\nper sample: top-3 error m [rank of first photo within 10 m]")
    lines.append(f"{'':14s} {'knn_mask':>9s} " + " ".join(f"{n:>14s}" for n in res))
    for i, f in enumerate(sa.file_name):
        lines.append(f"{f:14s} {base[i]:9.1f} " + " ".join(f"{res[n][i][0]:8.1f} [{res[n][i][2]:3d}]" for n in res))
    lines.append("\nNo setting was tuned on these 10 images. Caveat: only 10 test images, 8 from one spot.")
    out = "\n".join(lines); print(out)
    (HERE / "fuse_out.txt").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
