"""Fair comparison on the holdout split (dataset_holdout: database = 984 train photos, queries = 96 photos of 14 whole
stations never in the database). DINOv2 needs no training, so its holdout numbers are honest; compare with
runs/D_ho/eval_retrieval.txt (ConvNeXt trained on the 984 only). Optional extra descriptor files for fusion.
Descriptors: v1/dino_<variant>.npz (from dino_features.py), rows in dataset_all order.
Position rule grid: weighted mean of top-K (softmax(s/T)); the 10 samples (database = all 1080) shown as a check.
Also: fusion with D_ho (its whole-image descriptor, computed here from runs/D_ho) by summing z-scored similarities.
Outputs: v1/dino_holdout_out.txt, report_materials/results/dino_holdout_out.txt
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe dino_holdout.py
"""
import importlib.util, itertools, math, sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
ALL, HO = ROOT / "dataset_all" / "train.csv", ROOT / "dataset_holdout"
SAMP = ROOT / "5190 final template" / "train"
R = 6371000.0
VARIANTS = ["cls224", "mean224", "gem224", "meanmask224", "clsmean224", "cls322", "mean322", "gem322", "meanmask322",
            "clsmean322", "cls448", "gem448", "clsmean448", "cls518", "gem518", "clsmean518"]


def main():
    import torch, torch.nn.functional as F
    from PIL import Image, ImageOps
    al = pd.read_csv(ALL); tr = pd.read_csv(HO / "train.csv"); va = pd.read_csv(HO / "val.csv")
    sa = pd.read_csv(SAMP / "metadata.csv")
    row = {f: i for i, f in enumerate(al.file_name)}
    itr = np.array([row[f] for f in tr.file_name]); iva = np.array([row[f] for f in va.file_name])
    lat0, lon0 = al.Latitude.mean(), al.Longitude.mean()
    xy = lambda la, lo: np.stack([R * np.radians(np.asarray(lo) - lon0) * math.cos(math.radians(lat0)),
                                  R * np.radians(np.asarray(la) - lat0)], -1)
    P = xy(al.Latitude, al.Longitude); PQ = xy(sa.Latitude, sa.Longitude)

    def pos(s, ids, K, T):
        o = np.argsort(-s)[:K]; v = s[o]; w = np.exp((v - v.max()) / T); w /= w.sum()
        return w @ P[ids[o]]

    def evaluate(Sh, Ss):
        """Sh [96,984] holdout sims, Ss [10,1080] sample sims -> list of (holdout mean, median, samples mean, K, T)."""
        res = []
        for K, T in itertools.product([1, 3, 5, 10, 20], [0.02, 0.05, 0.1, 0.2]):
            eh = np.array([np.linalg.norm(pos(Sh[m], itr, K, T) - P[iva[m]]) for m in range(len(iva))])
            es = np.array([np.linalg.norm(pos(Ss[m], np.arange(len(al)), K, T) - PQ[m]) for m in range(len(sa))])
            res.append((eh.mean(), np.median(eh), (eh > 25).mean(), es.mean(), K, T))
        return sorted(res)

    # D_ho whole-image descriptor (ConvNeXt trained on the 984 only)
    spec = importlib.util.spec_from_file_location("dho", HERE / "runs" / "D_ho" / "model.py")
    mod = importlib.util.module_from_spec(spec); sys.modules["dho"] = mod; spec.loader.exec_module(mod)
    m = mod.Model(HERE / "runs" / "D_ho" / "model.pt").eval(); bb = m.model.backbone
    load = lambda p: ImageOps.exif_transpose(Image.open(p)).convert("RGB")

    @torch.no_grad()
    def dho(paths):
        out = []
        for i in range(0, len(paths), 32):
            x = torch.stack([m._prepare(load(p)) for p in paths[i:i + 32]]).float()
            out.append(F.normalize(bb.classifier(bb.avgpool(bb.features(x))).float(), dim=1))
        return torch.cat(out).numpy()

    Dh = dho([ALL.parent / f for f in al.file_name]); Qh = dho([SAMP / f for f in sa.file_name])
    z = lambda S: (S - S.mean(1, keepdims=True)) / S.std(1, keepdims=True)
    L = ["holdout: database 984 own photos, queries 96 own photos of 14 unseen stations; samples: database 1080", "",
         "descriptor            | best holdout mean  median  >25m | samples |  K   T"]
    sims = {"D_ho (ConvNeXt, trained on 984)": (Dh[iva] @ Dh[itr].T, Qh @ Dh.T)}
    for v in VARIANTS:
        d = np.load(HERE / f"dino_{v}.npz"); D, Q = d["db"], d["q"]
        sims[f"DINOv2 {v}"] = (D[iva] @ D[itr].T, Q @ D.T)
    for v in ("cls322", "clsmean322", "gem322", "cls448", "clsmean448", "cls518", "clsmean518"):
        a, b = sims[f"DINOv2 {v}"], sims["D_ho (ConvNeXt, trained on 984)"]
        sims[f"DINOv2 {v} + D_ho"] = (z(a[0]) + z(b[0]), z(a[1]) + z(b[1]))
    for name, (Sh, Ss) in sims.items():
        r = evaluate(Sh, Ss)[0]
        L.append(f"{name:36s} | {r[0]:8.2f} {r[1]:8.2f} {r[2]:5.1%} | {r[3]:7.2f} | {r[4]:2d} {r[5]:4.2f}")
    out = "\n".join(L); print(out)
    (HERE / "dino_holdout_out.txt").write_text(out + "\n", encoding="utf-8")
    (ROOT / "report_materials" / "results" / "dino_holdout_out.txt").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
