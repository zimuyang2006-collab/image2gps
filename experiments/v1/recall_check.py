"""Read-only: is the right photo among the candidates at all?
For every course sample, with the knn_mask descriptor (submission_knn_mask):
  - best rank (out of 1080) of an own photo within 10 m of the true position
  - oracle error: if we could perfectly pick the nearest photo among the top-K candidates (K = 10, 30, 100, 1080)
Output: v1/recall_check_out.txt.   Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe recall_check.py
"""
import importlib.util, math, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SUB, SAMP = ROOT / "submission_knn_mask", ROOT / "5190 final template" / "train"
R_EARTH = 6371000.0


def main():
    spec = importlib.util.spec_from_file_location("knn_mask_sub", SUB / "model.py")
    mod = importlib.util.module_from_spec(spec); sys.modules["knn_mask_sub"] = mod; spec.loader.exec_module(mod)
    sub = mod.Model(SUB / "model.pt").eval(); net = sub.model; bb = net.backbone
    S = sub.cfg["scale_m"]; lat0, lon0 = sub.cfg["origin"]
    xydb = net.db_xy.numpy().astype(np.float64) * S
    sa = pd.read_csv(SAMP / "metadata.csv")
    lines = ["sample        n<10m  best rank<10m   oracle err top10 / top30 / top100 / all   (knn_mask err)"]
    with torch.no_grad():
        x = torch.stack([sub._prepare(SAMP / f) for f in sa.file_name]).float()
        f4 = bb.features(x); keep = net.keep_cells(f4)
        a = (keep.float() @ net.area.flatten(1)).clamp(max=1).view(-1, 1, 7, 7)
        g = F.normalize(bb.classifier((f4 * a).sum((2, 3), keepdim=True) / a.sum((2, 3), keepdim=True)).float(), dim=1)
        sims = (g @ net.db_feat.t()).numpy()
        preds = np.array(sub.predict([SAMP / f for f in sa.file_name]))
    for i, f in enumerate(sa.file_name):
        t = np.array([R_EARTH * math.radians(sa.Longitude[i] - lon0) * math.cos(math.radians(lat0)),
                      R_EARTH * math.radians(sa.Latitude[i] - lat0)])
        d = np.linalg.norm(xydb - t, axis=1)
        order = np.argsort(-sims[i]); rank_of = np.empty(len(order), int); rank_of[order] = np.arange(1, len(order) + 1)
        near = np.where(d < 10)[0]
        br = rank_of[near].min() if len(near) else -1
        orc = [d[order[:k]].min() for k in (10, 30, 100, len(order))]
        p = preds[i]
        pe = math.hypot(R_EARTH * math.radians(p[1] - lon0) * math.cos(math.radians(lat0)) - t[0],
                        R_EARTH * math.radians(p[0] - lat0) - t[1])
        lines.append(f"{f:13s} {len(near):5d}  {br:8d}        {orc[0]:6.1f} / {orc[1]:5.1f} / {orc[2]:5.1f} / {orc[3]:4.1f}      ({pe:.1f})")
    out = "\n".join(lines); print(out)
    (HERE / "recall_check_out.txt").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
