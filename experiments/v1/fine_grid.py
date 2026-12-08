"""Read-only: finer grids for "match only the seen parts".

Grids: stage4 (7x7 map) 3x3 [current submission], 4x4; stage3 (14x14 map) 5x5, 6 rows x 5 cols, 7x7.
Rejection: a query cell is never-seen if its best similarity s1 < 5th percentile of s1 of own photos' cells
(leave-station-out, per grid). At least 2 cells kept.
Two ways to compare with each own photo:
  masked  : kept area -> one whole-image stage4 descriptor -> kNN against whole-image descriptors (= submission)
  cell    : photo score = mean over KEPT query cells of the best similarity among that photo's cells at
            neighbouring positions (the photo's extra content, e.g. a new building, is never compared)
then softmax-weighted mean of the top-10 photos (k=10, T=0.1 as in the submission).
Also: best rank of an own photo within 10 m of the truth, to see whether the right photos come into reach.
Model D_all (runs/D_all), database 1080 own photos, test = 10 course samples. Nothing trained or modified.
Output: v1/fine_grid_out.txt.   Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe fine_grid.py
"""
import importlib.util, math, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import patch_vote_all as PA

CONFIGS = [("s4", (3, 3)), ("s4", (4, 4)), ("s3", (5, 5)), ("s3", (6, 5)), ("s3", (7, 7))]
EXCL, PCT, MIN_KEEP, K, T = 2.5, 5, 2, 10, 0.1


def cell_area(R, C, n):
    a = np.zeros((R * C, n, n))
    for r in range(R):
        r0, r1 = (r * n) // R, -(-((r + 1) * n) // R)
        for c in range(C):
            c0, c1 = (c * n) // C, -(-((c + 1) * n) // C)
            a[r * C + c, r0:r1, c0:c1] = 1
    return a


def knn_w(s, k=K, t=T):
    top = np.argsort(-s)[:k]; w = np.exp((s[top] - s[top].max()) / t)
    return top, w / w.sum()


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
    def extract(paths, keep_maps=False):
        out = {"g": [], "f4": [], **{c: [] for c in CONFIGS}}
        for i in range(0, len(paths), 32):
            x = torch.stack([m._prepare(p) for p in paths[i:i + 32]]).float().to(dev)
            f3 = bb.features[:6](x); f4 = bb.features[6:](f3)
            out["g"].append(F.normalize(bb.classifier(bb.avgpool(f4)), dim=1).cpu())
            if keep_maps:
                out["f4"].append(f4.cpu())
            for st, gr in CONFIGS:
                f = f4 if st == "s4" else f3
                out[(st, gr)].append(F.normalize(F.adaptive_avg_pool2d(f, gr).flatten(2).transpose(1, 2), dim=-1).cpu())
            print(f"  {min(i + 32, len(paths))}/{len(paths)}", end="\r")
        print()
        return {k: torch.cat(v) for k, v in out.items() if v}

    @torch.no_grad()
    def masked_desc(f4, area7):
        a = torch.tensor(area7, dtype=f4.dtype)
        pooled = (f4 * a).sum((1, 2), keepdim=True) / a.sum()
        return F.normalize(bb.classifier(pooled.unsqueeze(0).to(dev)).cpu(), dim=1)[0].numpy().astype(np.float64)

    db_df = pd.read_csv(PA.DB_CSV); sa = pd.read_csv(PA.SAMP / "metadata.csv")
    xydb = PA.to_xy(db_df.Latitude, db_df.Longitude, origin); xyq = PA.to_xy(sa.Latitude, sa.Longitude, origin)
    print("database (1080)"); db = extract([PA.DB_CSV.parent / f for f in db_df.file_name])
    print("samples (10)"); q = extract([PA.SAMP / f for f in sa.file_name], keep_maps=True)
    gdb = db["g"].numpy().astype(np.float64)
    D = np.linalg.norm(xydb[:, None] - xydb[None], axis=-1)
    dq = np.linalg.norm(xydb[None] - xyq[:, None], axis=-1)            # [10, N]

    def best_rank(s, i):
        near = np.where(dq[i] < 10)[0]
        if len(near) == 0:
            return -1
        order = np.argsort(-s); r = np.empty(len(s), int); r[order] = np.arange(1, len(s) + 1)
        return int(r[near].min())

    res, ranks, kept = {}, {}, {}
    gq = q["g"].numpy().astype(np.float64)
    res["whole image (no rejection)"] = []; ranks["whole image (no rejection)"] = []
    for i in range(len(xyq)):
        s = gdb @ gq[i]; top, w = knn_w(s)
        res["whole image (no rejection)"].append(np.linalg.norm(w @ xydb[top] - xyq[i])); ranks["whole image (no rejection)"].append(best_rank(s, i))
    lines = []
    for st, (R, C) in CONFIGS:
        key = (st, (R, C)); n = 7 if st == "s4" else 14
        cdb = db[key].numpy().astype(np.float64); cq = q[key].numpy().astype(np.float64)
        mask = PA.neighbour_mask(R, C)
        print(f"{st} {R}x{C}: normal s1 ...")
        s1n = np.concatenate([PA.cell_best(cdb[i], cdb[D[i] > EXCL], mask).max(1) for i in range(len(xydb))])
        floor = np.percentile(s1n, PCT)
        area = cell_area(R, C, n)
        tag = f"{st} {R}x{C}"
        for how in ("masked", "cell"):
            res[f"{tag} {how}"], ranks[f"{tag} {how}"], kept[f"{tag} {how}"] = [], [], []
        for i in range(len(xyq)):
            b = PA.cell_best(cq[i], cdb, mask)                       # [P, N]
            s1 = b.max(1); keep = s1 >= floor
            if keep.sum() < MIN_KEEP:
                keep = np.zeros(len(s1), bool); keep[np.argsort(-s1)[:MIN_KEEP]] = True
            ar = np.clip(area[keep].sum(0), 0, 1)
            if n == 14:
                ar = ar.reshape(7, 2, 7, 2).max((1, 3))               # 14x14 kept area -> 7x7 stage4 area
            s = gdb @ masked_desc(q["f4"][i], ar); top, w = knn_w(s)
            res[f"{tag} masked"].append(np.linalg.norm(w @ xydb[top] - xyq[i])); ranks[f"{tag} masked"].append(best_rank(s, i))
            s = b[keep].mean(0); top, w = knn_w(s)
            res[f"{tag} cell"].append(np.linalg.norm(w @ xydb[top] - xyq[i])); ranks[f"{tag} cell"].append(best_rank(s, i))
            kept[f"{tag} masked"].append(f"{int(keep.sum())}/{R * C}"); kept[f"{tag} cell"].append(f"{int(keep.sum())}/{R * C}")
        lines.append(f"{tag}: floor (p{PCT} of own cells' s1) = {floor:.3f}")

    lines.append("\n=== 10 course samples: error (m) ===")
    for k_, e in res.items():
        e = np.array(e); lines.append(f"{k_:28s} mean {e.mean():6.2f}  median {np.median(e):6.2f}  >25m {(e > 25).sum()}")
    names = list(sa.file_name)
    lines.append("\nper sample: error m [best rank of an own photo within 10 m] (cells kept)")
    lines.append(f"{'':28s} " + "  ".join(f"{f[4:8]:>16s}" for f in names))
    for k_ in res:
        lines.append(f"{k_:28s} " + "  ".join(f"{res[k_][i]:5.1f}[{ranks[k_][i]:4d}]" + (f"({kept[k_][i]})" if k_ in kept else "") .rjust(0)
                                           for i in range(len(names))))
    lines.append("\nCaveat: only 10 test images, 8 from one spot. The 5th percentile was fixed in advance.")
    out = "\n".join(lines); print(out)
    (HERE / "fine_grid_out.txt").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
