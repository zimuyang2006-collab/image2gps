"""Why is the holdout error ~19 m? Breakdown for D_ho (ConvNeXt trained on the 984) and DINOv2 cls448 + D_ho fusion:
  floor        distance from each held-out photo to the nearest database photo (best possible single-photo answer)
  rank         rank of the first database photo within 10 m of the truth in the retrieval list
  top-1 error  and how much of the mean error comes from photos with error > 25 m
Output: v1/holdout_breakdown_out.txt, report_materials/results/holdout_breakdown_out.txt
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe holdout_breakdown.py
"""
import importlib.util, math, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
ALL, HO = ROOT / "dataset_all" / "train.csv", ROOT / "dataset_holdout"
R = 6371000.0


def main():
    al = pd.read_csv(ALL); tr = pd.read_csv(HO / "train.csv"); va = pd.read_csv(HO / "val.csv")
    row = {f: i for i, f in enumerate(al.file_name)}
    itr = np.array([row[f] for f in tr.file_name]); iva = np.array([row[f] for f in va.file_name])
    lat0, lon0 = al.Latitude.mean(), al.Longitude.mean()
    P = np.stack([R * np.radians(al.Longitude - lon0) * math.cos(math.radians(lat0)), R * np.radians(al.Latitude - lat0)], 1)
    spec = importlib.util.spec_from_file_location("dho", HERE / "runs" / "D_ho" / "model.py")
    mod = importlib.util.module_from_spec(spec); sys.modules["dho"] = mod; spec.loader.exec_module(mod)
    m = mod.Model(HERE / "runs" / "D_ho" / "model.pt").eval(); bb = m.model.backbone
    with torch.no_grad():
        D = []
        for i in range(0, len(al), 32):
            x = torch.stack([m._prepare(ImageOps.exif_transpose(Image.open(ALL.parent / f)).convert("RGB"))
                             for f in al.file_name[i:i + 32]]).float()
            D.append(F.normalize(bb.classifier(bb.avgpool(bb.features(x))).float(), dim=1))
        D = torch.cat(D).numpy()
    dn = np.load(HERE / "dino_cls448.npz")["db"]
    z = lambda S: (S - S.mean(1, keepdims=True)) / S.std(1, keepdims=True)
    sets = {"D_ho (ConvNeXt)": (D[iva] @ D[itr].T, 5, 0.02),
            "DINOv2 cls448 + D_ho": (z(D[iva] @ D[itr].T) + z(dn[iva] @ dn[itr].T), 3, 0.2)}
    dist = np.linalg.norm(P[iva][:, None] - P[itr][None], axis=-1)              # [96,984]
    floor = dist.min(1)
    L = [f"96 held-out photos (14 stations), database 984 photos",
         f"floor (nearest database photo): mean {floor.mean():.1f} m, median {np.median(floor):.1f} m, max {floor.max():.1f} m",
         f"database photos within 10 m of a held-out photo: median {np.median((dist < 10).sum(1)):.0f}, "
         f"none for {(dist.min(1) >= 10).sum()} photos", ""]
    for name, (S, K, T) in sets.items():
        o = np.argsort(-S, 1); d_sorted = np.take_along_axis(dist, o, 1)
        rank = np.array([int(np.argmax(r < 10)) + 1 if (r < 10).any() else 999 for r in d_sorted])
        top1 = d_sorted[:, 0]
        pos = []
        for q in range(len(iva)):
            v = S[q, o[q, :K]]; w = np.exp((v - v.max()) / T); w /= w.sum(); pos.append(w @ P[itr][o[q, :K]])
        err = np.linalg.norm(np.array(pos) - P[iva], axis=1)
        big = err > 25
        L += [f"== {name}",
              f"  final error mean {err.mean():.1f} m, median {np.median(err):.1f} m",
              f"  first photo within 10 m: rank 1 for {(rank == 1).mean():.0%}, within top 5 {(rank <= 5).mean():.0%}, "
              f"within top 30 {(rank <= 30).mean():.0%}",
              f"  top-1 photo error: median {np.median(top1):.1f} m; top-1 > 25 m for {(top1 > 25).mean():.0%}",
              f"  photos with final error > 25 m: {big.mean():.0%} of photos, but {err[big].sum() / err.sum():.0%} of the "
              f"total error (their mean {err[big].mean():.0f} m); the rest: mean {err[~big].mean():.1f} m",
              f"  without the > 25 m cases the mean would be {err[~big].mean():.1f} m"]
    out = "\n".join(L); print(out)
    (HERE / "holdout_breakdown_out.txt").write_text(out + "\n", encoding="utf-8")
    (ROOT / "report_materials" / "results" / "holdout_breakdown_out.txt").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
