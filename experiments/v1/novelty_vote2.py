"""Test-time novelty rejection, 3x3 / 4x4 / 4x3 cells, two ways to use the kept cells.

Normal = s1 (best-match cosine similarity) of cells of our own photos, leave-station-out (2.5 m).
At test time a cell with s1 < p-th percentile of normal (p = 1, 5, 10, 20) is treated as never-seen.
  vote   : the kept cells vote for photos (as in novelty_vote.py)
  masked : the kept cells' area of the 7x7 feature map is averaged into ONE whole-image descriptor
           (same LayerNorm as D_all), which is matched against the 1080 whole-image descriptors (kNN5)
Baselines: D_all region output (leaderboard 28.58 m) and whole-image kNN5 (= submission_knn idea).
Model D_all, database = 1080 own photos, evaluation = 10 course samples. Nothing trained or modified.
Output: v1/novelty_vote2_out.txt
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe novelty_vote2.py
"""
import math, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import patch_vote_all as PA

GRIDS, SPATIAL, EXCL, MIN_KEEP = [(3, 3), (4, 4), (4, 3)], True, 2.5, 2
PCTS = [1, 5, 10, 20]
FM = 7  # stage4 feature map size


def keep_floor(s1, floor, min_keep=MIN_KEEP):
    keep = s1 >= floor
    if keep.sum() < min_keep:
        keep = np.zeros(len(s1), bool); keep[np.argsort(-s1)[:min_keep]] = True
    return keep


def cell_area(R, C, n=FM):
    """[R*C, n, n] 0/1 masks: the feature-map area that adaptive_avg_pool2d uses for each cell."""
    a = np.zeros((R * C, n, n))
    for r in range(R):
        r0, r1 = (r * n) // R, -(-((r + 1) * n) // R)
        for c in range(C):
            c0, c1 = (c * n) // C, -(-((c + 1) * n) // C)
            a[r * C + c, r0:r1, c0:c1] = 1
    return a


def main():
    import importlib.util
    import pandas as pd
    import torch
    import torch.nn.functional as F

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = importlib.util.spec_from_file_location("dall_model", PA.MODEL_DIR / "model.py")
    mod = importlib.util.module_from_spec(spec); sys.modules["dall_model"] = mod; spec.loader.exec_module(mod)
    m = mod.Model(PA.MODEL_DIR / "model.pt").eval(); m.model.to(dev)
    bb, origin, S_M = m.model.backbone, m.cfg["origin"], m.cfg["scale_m"]

    @torch.no_grad()
    def extract(paths, keep_map=False, bs=32):
        out = {"g": [], "pos": [], "f4": [], **{g: [] for g in GRIDS}}
        for i in range(0, len(paths), bs):
            x = torch.stack([m._prepare(p) for p in paths[i:i + bs]]).float().to(dev)
            f4 = bb.features(x); g = bb.classifier(bb.avgpool(f4))
            out["pos"].append((m.model.head(g).softmax(-1) @ m.model.centers * S_M).cpu())
            out["g"].append(F.normalize(g, dim=1).cpu())
            if keep_map:
                out["f4"].append(f4.cpu())
            for gr in GRIDS:
                c = F.adaptive_avg_pool2d(f4, gr).flatten(2).transpose(1, 2)
                out[gr].append(F.normalize(c, dim=-1).cpu())
            print(f"  {min(i + bs, len(paths))}/{len(paths)}", end="\r")
        print()
        return {k: torch.cat(v) for k, v in out.items() if v}

    @torch.no_grad()
    def masked_desc(f4, area):
        """f4 [768,7,7] torch, area [7,7] 0/1 -> normalised descriptor from that area only."""
        a = torch.tensor(area, dtype=f4.dtype)
        pooled = (f4 * a).sum((1, 2), keepdim=True) / a.sum()
        return F.normalize(bb.classifier(pooled.unsqueeze(0).to(dev)).cpu(), dim=1)[0].numpy().astype(np.float64)

    db_df = pd.read_csv(PA.DB_CSV); sa = pd.read_csv(PA.SAMP / "metadata.csv")
    xydb = PA.to_xy(db_df.Latitude, db_df.Longitude, origin); xyq = PA.to_xy(sa.Latitude, sa.Longitude, origin)
    print("database (1080)"); db = extract([PA.DB_CSV.parent / f for f in db_df.file_name])
    print("samples (10)"); q = extract([PA.SAMP / f for f in sa.file_name], keep_map=True)
    dbn = {k: v.numpy().astype(np.float64) for k, v in db.items()}
    gq = q["g"].numpy().astype(np.float64)
    D = np.linalg.norm(xydb[:, None] - xydb[None], axis=-1)

    err = lambda p, i: float(np.linalg.norm(p - xyq[i]))
    res = {"D_all output (leaderboard 28.58 m)": ([err(q["pos"][i].numpy(), i) for i in range(len(xyq))], None),
           "whole-image kNN5": ([err(PA.knn(gq[i], dbn["g"], xydb), i) for i in range(len(xyq))], None)}
    lines = []
    for gr in GRIDS:
        n, tag = gr[0] * gr[1], f"{gr[0]}x{gr[1]}"
        mask = PA.neighbour_mask(*gr) if SPATIAL else None
        area = cell_area(*gr)
        s1_norm = np.concatenate([PA.cell_best(dbn[gr][i], dbn[gr][D[i] > EXCL], mask).max(1) for i in range(len(xydb))])
        qc = q[gr].numpy().astype(np.float64)
        bests = [PA.cell_best(qc[i], dbn[gr], mask) for i in range(len(xyq))]
        s1_test = np.concatenate([b.max(1) for b in bests])
        lines.append(f"{tag}  s1 normal: " + " ".join(f"p{p}={np.percentile(s1_norm, p):.3f}" for p in (1, 5, 10, 20, 50))
                     + "  | samples: " + " ".join(f"p{p}={np.percentile(s1_test, p):.3f}" for p in (1, 5, 10, 20, 50)))
        allk = np.ones(n, bool)
        res[f"{tag} vote, none dropped"] = ([err(PA.vote_photo(b, allk, xydb), i) for i, b in enumerate(bests)], [n] * 10)
        for p in PCTS:
            fl = np.percentile(s1_norm, p)
            ev, em, ks = [], [], []
            for i, b in enumerate(bests):
                keep = keep_floor(b.max(1), fl); ks.append(int(keep.sum()))
                ev.append(err(PA.vote_photo(b, keep, xydb), i))
                kept_area = np.clip(area[keep].sum(0), 0, 1)
                em.append(err(PA.knn(masked_desc(q["f4"][i], kept_area), dbn["g"], xydb), i))
            res[f"{tag} vote,   drop s1<p{p} ({fl:.3f})"] = (ev, ks)
            res[f"{tag} masked, drop s1<p{p} ({fl:.3f})"] = (em, ks)

    lines.append("\n=== 10 course samples: error (m) ===")
    for name, (e, _) in res.items():
        e = np.array(e)
        lines.append(f"{name:42s} mean {e.mean():6.2f}  median {np.median(e):6.2f}  >25m {(e > 25).sum()}")
    lines.append("\nper sample error (m), [cells kept]; columns = " + ", ".join(f[4:8] for f in sa.file_name))
    for name, (e, k) in res.items():
        lines.append(f"{name:42s} " + " ".join(f"{v:5.1f}" + (f"[{k[i]:2d}]" if k else "") for i, v in enumerate(e)))
    lines.append("\nThe percentile p is a fixed choice (p5 is the usual default); choosing it from these 10 images would be tuning on the test.")
    lines.append("Caveat: only 10 test images, 8 from one spot.")
    out = "\n".join(lines); print(out)
    (HERE / "novelty_vote2_out.txt").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
