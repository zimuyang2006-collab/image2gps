"""Test-time novelty rejection: a query cell that matches NOTHING we have seen is dropped before voting.

"Seen" is defined from our own photos only, without using any error or any test label:
  1. leave-station-out on the 1080 own photos -> for every cell, s1 = cosine similarity of its best match
     (all of these are known scenes, so this is what a NORMAL match looks like);
  2. floor = the p-th percentile of that s1 distribution (p = 1, 5, 10, 20 set by hand);
  3. at test time a cell with s1 < floor is treated as never-seen and does not vote (at least 2 cells always vote).
Cells: D_all stage4 feature map, 3x3, spatial (neighbouring positions only), photo voting (the setting
chosen in learn_threshold.py). Evaluation: 10 course samples. Nothing is trained or modified.
Output: v1/novelty_vote_out.txt
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe novelty_vote.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import patch_vote_all as PA

GRID, SPATIAL, EXCL, MIN_KEEP = (3, 3), True, 2.5, 2
PCTS = [1, 5, 10, 20]


def keep_floor(s1, floor, min_keep=MIN_KEEP):
    keep = s1 >= floor
    if keep.sum() < min_keep:
        keep = np.zeros(len(s1), bool); keep[np.argsort(-s1)[:min_keep]] = True
    return keep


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
    def extract(paths, bs=32):
        cells, pos = [], []
        for i in range(0, len(paths), bs):
            x = torch.stack([m._prepare(p) for p in paths[i:i + bs]]).float().to(dev)
            f4 = bb.features(x); g = bb.classifier(bb.avgpool(f4))
            pos.append((m.model.head(g).softmax(-1) @ m.model.centers * S_M).cpu())
            c = F.adaptive_avg_pool2d(f4, GRID).flatten(2).transpose(1, 2)
            cells.append(F.normalize(c, dim=-1).cpu())
            print(f"  {min(i + bs, len(paths))}/{len(paths)}", end="\r")
        print()
        return torch.cat(cells).numpy().astype(np.float64), torch.cat(pos).numpy().astype(np.float64)

    db_df = pd.read_csv(PA.DB_CSV); sa = pd.read_csv(PA.SAMP / "metadata.csv")
    xydb = PA.to_xy(db_df.Latitude, db_df.Longitude, origin); xyq = PA.to_xy(sa.Latitude, sa.Longitude, origin)
    print("database (1080)"); dbc, _ = extract([PA.DB_CSV.parent / f for f in db_df.file_name])
    print("samples (10)"); qc, qpos = extract([PA.SAMP / f for f in sa.file_name])
    mask = PA.neighbour_mask(*GRID) if SPATIAL else None

    # 1) what a normal (seen) match looks like: s1 of every cell, leave-station-out on own photos
    D = np.linalg.norm(xydb[:, None] - xydb[None], axis=-1)
    s1_norm = np.concatenate([PA.cell_best(dbc[i], dbc[D[i] > EXCL], mask).max(1) for i in range(len(xydb))])
    floors = {p: np.percentile(s1_norm, p) for p in PCTS}

    # 2) test-time rejection on the 10 samples
    bests = [PA.cell_best(qc[i], dbc, mask) for i in range(len(xyq))]
    lines = ["s1 of normal cells (own photos, leave-station-out): " +
             "  ".join(f"p{p}={np.percentile(s1_norm, p):.3f}" for p in (1, 5, 10, 20, 50))]
    lines.append("s1 of the 10 samples' cells:                        " +
                 "  ".join(f"p{p}={np.percentile(np.concatenate([b.max(1) for b in bests]), p):.3f}" for p in (1, 5, 10, 20, 50)))
    res = {"D_all output (leaderboard)": np.linalg.norm(qpos - xyq, axis=1)}
    kept = {}
    allk = np.ones(GRID[0] * GRID[1], bool)
    res["cells vote, none dropped"] = np.array([np.linalg.norm(PA.vote_photo(b, allk, xydb) - xyq[i]) for i, b in enumerate(bests)])
    kept["cells vote, none dropped"] = [9] * len(bests)
    for p in PCTS:
        e, k = [], []
        for i, b in enumerate(bests):
            keep = keep_floor(b.max(1), floors[p])
            e.append(np.linalg.norm(PA.vote_photo(b, keep, xydb) - xyq[i])); k.append(int(keep.sum()))
        res[f"drop cells with s1 < p{p} ({floors[p]:.3f})"] = np.array(e); kept[f"drop cells with s1 < p{p} ({floors[p]:.3f})"] = k
    lines.append("\n=== 10 course samples: error (m) ===")
    for name, e in res.items():
        lines.append(f"{name:40s} mean {e.mean():6.2f}  median {np.median(e):6.2f}  >25m {(e > 25).sum()}")
    lines.append("\nper sample: error (m) / cells kept out of 9")
    names = list(res)
    lines.append(f"{'':14s}" + " | ".join(n.split(' (')[0][:22] for n in names))
    for i, fn in enumerate(sa.file_name):
        lines.append(f"{fn:14s}" + " | ".join(f"{res[n][i]:6.1f}" + (f" ({kept[n][i]}/9)" if n in kept else "      ") for n in names))
    lines.append("\nCaveat: only 10 test images, 8 from one spot.")
    out = "\n".join(lines); print(out)
    (HERE / "novelty_vote_out.txt").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
