"""Build submission_knn/ from D_all: store the 1080 own photos' features + positions in model.pt,
choose k and T by leave-station-out on the own photos only, then self-test on the 10 course samples
through the submission's own Model.predict. Nothing existing is modified.
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe build_knn_submission.py
"""
import importlib.util, math, re, shutil, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = HERE / "runs" / "D_all"
OUT = ROOT / "submission_knn"
DB_CSV = ROOT / "dataset_all" / "train.csv"
SAMP = ROOT / "5190 final template" / "train"
R_EARTH, EXCL = 6371000.0, 2.5
KS, TS = [1, 3, 5, 10, 20], [0.01, 0.02, 0.05, 0.1]


def load(py, name, weights):
    spec = importlib.util.spec_from_file_location(name, py)
    mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod)
    return mod, mod.Model(weights).eval()


def hav(a, b):
    p1, p2 = np.radians(a[:, 0]), np.radians(b[:, 0]); dl = np.radians(b[:, 1] - a[:, 1])
    h = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(h))


def main():
    assert not OUT.exists(), f"{OUT} already exists - not overwriting"
    _, m = load(SRC / "model.py", "dall_model", SRC / "model.pt")
    cfg = dict(m.cfg); S = cfg["scale_m"]; lat0, lon0 = cfg["origin"]

    db = pd.read_csv(DB_CSV)
    xy = np.stack([R_EARTH * np.radians(db.Longitude - lon0) * math.cos(math.radians(lat0)),
                   R_EARTH * np.radians(db.Latitude - lat0)], 1)                       # metres
    feats = []
    with torch.no_grad():
        for i in range(0, len(db), 32):
            x = torch.stack([m._prepare(DB_CSV.parent / f) for f in db.file_name[i:i + 32]]).float()
            feats.append(F.normalize(m.model.backbone(x), dim=1))
            print(f"  features {min(i + 32, len(db))}/{len(db)}", end="\r")
    print()
    feat = torch.cat(feats)
    fn = feat.numpy().astype(np.float64)

    # choose k, T on own photos only (leave-station-out)
    D = np.linalg.norm(xy[:, None] - xy[None], axis=-1); sim = fn @ fn.T
    best = None
    print("leave-station-out on own photos (mean error m):")
    for k in KS:
        row = []
        for T in TS:
            e = []
            for i in range(len(xy)):
                ok = np.where(D[i] > EXCL)[0]; s = sim[i, ok]; top = np.argsort(-s)[:k]
                w = np.exp((s[top] - s[top].max()) / T); w /= w.sum()
                e.append(np.linalg.norm(w @ xy[ok[top]] - xy[i]))
            row.append(np.mean(e))
            if best is None or row[-1] < best[0]:
                best = (row[-1], k, T)
        print(f"  k={k:2d}  " + "  ".join(f"T={T}: {v:6.2f}" for T, v in zip(TS, row)))
    _, k, T = best
    print(f"chosen k={k}, T={T} (leave-station-out mean {best[0]:.2f} m)")

    # write submission_knn/
    OUT.mkdir()
    cfg_new = {"backbone": cfg["backbone"], "origin": cfg["origin"], "scale_m": S, "centers_m": cfg["centers_m"],
               "db_size": len(db), "k": k, "T": T}
    src = (HERE / "model_knn.py").read_text(encoding="utf-8")
    block = "# >>> CONFIG (filled in automatically by build_knn_submission.py) >>>\nCONFIG = " + repr(cfg_new) + "\n# <<< CONFIG <<<"
    (OUT / "model.py").write_text(re.sub(r"# >>> CONFIG.*?# <<< CONFIG <<<", lambda _: block, src, flags=re.S), encoding="utf-8")
    shutil.copy(SRC / "preprocess.py", OUT / "preprocess.py")
    sd = {k_: v for k_, v in m.model.state_dict().items()}
    sd["db_feat"] = feat.float().contiguous(); sd["db_xy"] = torch.tensor(xy / S, dtype=torch.float32)
    torch.save(sd, OUT / "model.pt")
    print("written", OUT)

    # self-test through the submission's own predict()
    _, sub = load(OUT / "model.py", "knn_sub", OUT / "model.pt")
    sa = pd.read_csv(SAMP / "metadata.csv")
    pred = np.array(sub.predict([SAMP / f for f in sa.file_name]))
    old = np.array(m.predict([SAMP / f for f in sa.file_name]))
    truth = sa[["Latitude", "Longitude"]].values
    e_new, e_old = hav(truth, pred), hav(truth, old)
    print("\nself-test on 10 course samples (error m):  D_all region output | kNN submission")
    for f, a, b in zip(sa.file_name, e_old, e_new):
        print(f"  {f:14s} {a:7.1f}  {b:7.1f}")
    print(f"  mean           {e_old.mean():7.2f}  {e_new.mean():7.2f}")
    print(f"  median         {np.median(e_old):7.2f}  {np.median(e_new):7.2f}")


if __name__ == "__main__":
    main()
