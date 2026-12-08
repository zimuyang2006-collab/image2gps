"""How many of the 7x7 fine locations are never seen, for: the 10 samples, 100 normal own photos (leave-station-out),
100 synthetic pasted-object photos (same as loftr_synth_calib.py). Fine location rule as loftr_v2_experiments.py:
stage-4 location vs stored 3x3 own-photo cells at neighbouring positions, never seen if best similarity < 0.296
(5th percentile on own photos, leave-station-out). Also prints the current 3x3 kept count for comparison.
Output: v1/fine_gate_stats_out.txt, report_materials/results/fine_gate_stats_out.txt
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe fine_gate_stats.py
"""
import importlib.util, math, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
SUB = ROOT / "submission_knn_mask"; DB_CSV = ROOT / "dataset_all" / "train.csv"
SAMP = ROOT / "5190 final template" / "train"; OBJ = ROOT / "insert_objects"
SKIP = {"car_05.jpg", "house_01.jpg", "fence_02.jpg"}; FLOOR, EXCL, N_OWN = 0.296, 2.5, 100


def main():
    spec = importlib.util.spec_from_file_location("knn_mask_sub", SUB / "model.py")
    mod = importlib.util.module_from_spec(spec); sys.modules["knn_mask_sub"] = mod; spec.loader.exec_module(mod)
    sub = mod.Model(SUB / "model.pt").eval(); net = sub.model; bb = net.backbone
    xydb = net.db_xy.numpy().astype(np.float64) * sub.cfg["scale_m"]
    db = pd.read_csv(DB_CSV); sa = pd.read_csv(SAMP / "metadata.csv")
    paths = [DB_CSV.parent / f for f in db.file_name]
    load = lambda p: ImageOps.exif_transpose(Image.open(p)).convert("RGB")
    R3 = torch.arange(7) * 3 // 7; cell_of = (R3[:, None] * 3 + R3[None, :]).flatten()
    dbc = net.db_cells.float()

    @torch.no_grad()
    def stats(im, excluded=None):
        f4 = bb.features(sub._prepare(im)[None].float())
        kept3 = int(net.keep_cells(f4).sum()) if excluded is None else None
        loc = F.normalize(f4.flatten(2).transpose(1, 2).float(), dim=-1)
        s = torch.einsum("bld,nqd->blnq", loc, dbc).masked_fill(~net.nb[cell_of][None, :, None, :], float("-inf"))
        if excluded is not None:
            s = s.masked_fill(excluded[None, None, :, None], float("-inf"))
        return int((s.amax(dim=(2, 3))[0] < FLOOR).sum()), kept3

    own_idx = np.random.RandomState(0).choice(len(db), N_OWN, replace=False)
    objs = [Image.open(p).convert("RGB") for p in sorted(OBJ.glob("*.jpg")) if p.name not in SKIP]
    rng = np.random.RandomState(1); L = []
    own, syn = [], []
    for i in own_idx:
        exc = torch.tensor(np.linalg.norm(xydb - xydb[i], axis=1) <= EXCL)
        im = load(paths[i]); own.append(stats(im, exc)[0])
        W, H = im.size; area = rng.uniform(0.40, 0.70); o = objs[rng.randint(len(objs))]; ar = o.width / o.height
        h = int(np.clip(math.sqrt(area * W * H / ar), 0.3 * H, H)); w = int(np.clip(h * ar, 0.3 * W, W))
        x0 = rng.randint(0, W - w + 1); y0 = rng.randint(int(0.2 * (H - h)), H - h + 1)
        im.paste(o.resize((w, h), Image.BICUBIC), (x0, y0)); syn.append(stats(im, exc)[0])
    own, syn = np.array(own), np.array(syn)
    L.append("never-seen fine locations (out of 49):")
    for name, v in (("normal own photos (LSO)", own), ("synthetic pasted-object", syn)):
        L.append(f"  {name:26s} p10 {np.percentile(v, 10):4.0f}  p25 {np.percentile(v, 25):4.0f}  median {np.median(v):4.0f}"
                 f"  p75 {np.percentile(v, 75):4.0f}  p90 {np.percentile(v, 90):4.0f}")
    L.append("  share of photos at or above a threshold t:   t: " + " ".join(f"{t:4d}" for t in (5, 8, 10, 12, 15, 20, 25)))
    for name, v in (("normal own", own), ("synthetic", syn)):
        L.append(f"  {name:43s}" + " ".join(f"{(v >= t).mean():4.2f}" for t in (5, 8, 10, 12, 15, 20, 25)))
    L.append("\n10 course samples: never-seen fine (of 49) | kept 3x3 cells (of 9) now")
    for f in sa.file_name:
        n, k3 = stats(load(SAMP / f)); L.append(f"  {f:13s} {n:3d} | {k3}")
    out = "\n".join(L); print(out)
    (HERE / "fine_gate_stats_out.txt").write_text(out + "\n", encoding="utf-8")
    (ROOT / "report_materials" / "results" / "fine_gate_stats_out.txt").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
