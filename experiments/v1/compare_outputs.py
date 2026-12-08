"""Read-only comparison of output rules for the packaged model D (submission/).

Uses D's own backbone features (768-d) and class logits; trains nothing, changes no file.
Queries: val (dataset/val.csv, 241) and the course's 10 sample images.
Database for retrieval: train photos (dataset/train.csv, 839), NOT val.

Methods (all give a position in local metres, error = distance to label):
  a_current      : sum_k p_k c_k                      (what D does now)
  b_local_R      : p renormalised on regions within R m of the argmax region, then weighted mean
  c_knn_k        : top-k most similar train photos (cosine), weights exp(sim/T), T=0.05
  d_hybrid_k     : like c, but each photo's weight is also multiplied by p of its own region

Usage (project root, venv active):   python v1\compare_outputs.py
Output is printed and saved to v1\compare_outputs_out.txt
"""
import importlib.util, math, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SUB = ROOT / "submission"
DS = ROOT / "dataset"
SAMP = ROOT / "5190 final template" / "train"
R_EARTH = 6371000.0
T = 0.05

# ---------------- pure numpy helpers ----------------
def to_xy(lat, lon, origin):
    lat0, lon0 = origin
    x = R_EARTH * np.radians(np.asarray(lon) - lon0) * math.cos(math.radians(lat0))
    y = R_EARTH * np.radians(np.asarray(lat) - lat0)
    return np.stack([x, y], -1)


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def a_current(p, C):
    return p @ C


def b_local(p, C, rad):
    out = np.zeros((len(p), 2))
    for i, pi in enumerate(p):
        k = pi.argmax()
        mask = np.linalg.norm(C - C[k], axis=1) <= rad
        w = pi * mask
        out[i] = (w / w.sum()) @ C
    return out


def c_knn(fq, fdb, xydb, k, w_extra=None):
    sim = fq @ fdb.T                                   # cosine (features are L2-normalised)
    out = np.zeros((len(fq), 2))
    for i in range(len(fq)):
        s = sim[i] if w_extra is None else sim[i]
        idx = np.argsort(-s)[:k]
        w = np.exp((s[idx] - s[idx].max()) / T)
        if w_extra is not None:
            w = w * w_extra[i][idx]
        out[i] = (w / w.sum()) @ xydb[idx]
    return out
# ---------------- end helpers ----------------


def load_model():
    spec = importlib.util.spec_from_file_location("sub_model", SUB / "model.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["sub_model"] = mod
    spec.loader.exec_module(mod)
    return mod.Model(SUB / "model.pt").eval()


@torch.no_grad()
def extract(m, paths, bs=32):
    F, L = [], []
    for i in range(0, len(paths), bs):
        x = torch.stack([m._prepare(p) for p in paths[i:i + bs]]).float()
        f = m.model.backbone(x)
        F.append(f.numpy())
        L.append(m.model.head(f).numpy())
        print(f"  {min(i + bs, len(paths))}/{len(paths)}", end="\r")
    print()
    return np.concatenate(F), np.concatenate(L)


def main():
    m = load_model()
    origin = m.cfg["origin"]
    C = np.array(m.cfg["centers_m"], dtype=np.float64)

    tr = pd.read_csv(DS / "train.csv")
    va = pd.read_csv(DS / "val.csv")
    sa = pd.read_csv(SAMP / "metadata.csv")
    sets = {
        "train(db)": ([DS / f for f in tr.file_name], to_xy(tr.Latitude, tr.Longitude, origin)),
        "val(241)": ([DS / f for f in va.file_name], to_xy(va.Latitude, va.Longitude, origin)),
        "samples(10)": ([SAMP / f for f in sa.file_name], to_xy(sa.Latitude, sa.Longitude, origin)),
    }
    feats = {}
    for name, (paths, xy) in sets.items():
        print("extracting", name)
        f, l = extract(m, paths)
        f = f / np.linalg.norm(f, axis=1, keepdims=True)
        feats[name] = (f, softmax(l), xy)

    fdb, pdb, xydb = feats["train(db)"]
    # region of each train photo = nearest centre (for the hybrid weight)
    reg_db = np.argmin(((xydb[:, None] - C[None]) ** 2).sum(-1), 1)

    lines = []
    for name in ["val(241)", "samples(10)"]:
        f, p, xy = feats[name]
        res = {"a_current": a_current(p, C)}
        for rad in (15, 30, 50):
            res[f"b_local_{rad}m"] = b_local(p, C, rad)
        for k in (1, 3, 5, 10):
            res[f"c_knn_{k}"] = c_knn(f, fdb, xydb, k)
        for k in (5, 10, 20):
            wx = p[:, reg_db] + 1e-3                      # [Nq, Ndb] prob of each db photo's region
            res[f"d_hybrid_{k}"] = c_knn(f, fdb, xydb, k, w_extra=wx)
        lines.append(f"\n=== {name}: mean / median error (m) ===")
        for key, pred in res.items():
            e = np.linalg.norm(pred - xy, axis=1)
            lines.append(f"{key:16s} mean {e.mean():6.2f}   median {np.median(e):6.2f}   max {e.max():6.1f}")
        if name == "samples(10)":
            lines.append("\nper-image error (m): file, a_current, b_local_30m, c_knn_5, d_hybrid_10")
            for i, fn in enumerate(sa.file_name):
                row = [np.linalg.norm(res[k][i] - xy[i]) for k in ("a_current", "b_local_30m", "c_knn_5", "d_hybrid_10")]
                lines.append(f"{fn:14s} " + "  ".join(f"{v:6.1f}" for v in row))
    out = "\n".join(lines)
    print(out)
    (HERE / "compare_outputs_out.txt").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
