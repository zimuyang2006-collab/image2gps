"""Build submission_knn_mask/ from D_all: whole-image + 3x3 cell features of the 1080 own photos,
cell-rejection floor = 5th percentile of own photos' s1 (leave-station-out, fixed in advance),
k and T chosen by leave-station-out on own photos only. Self-test on the 10 course samples.
Nothing existing is modified.  Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe build_knn_mask_submission.py
"""
import importlib.util, math, re, shutil, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import patch_vote_all as PA   # numpy helpers only

ROOT = HERE.parent
SRC, OUT = HERE / "runs" / "D_all", ROOT / "submission_knn_mask"
DB_CSV, SAMP = ROOT / "dataset_all" / "train.csv", ROOT / "5190 final template" / "train"
R_EARTH, EXCL, GRID, PCT, MIN_KEEP = 6371000.0, 2.5, (3, 3), 5, 2
KS, TS = [1, 3, 5, 10, 20], [0.01, 0.02, 0.05, 0.1]


def load(py, name, weights):
    spec = importlib.util.spec_from_file_location(name, py)
    mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod)
    return mod.Model(weights).eval()


def hav(a, b):
    p1, p2 = np.radians(a[:, 0]), np.radians(b[:, 0]); dl = np.radians(b[:, 1] - a[:, 1])
    h = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(h))


def main():
    assert not OUT.exists(), f"{OUT} already exists - not overwriting"
    m = load(SRC / "model.py", "dall_model", SRC / "model.pt")
    cfg = dict(m.cfg); S = cfg["scale_m"]; lat0, lon0 = cfg["origin"]
    bb = m.model.backbone
    db = pd.read_csv(DB_CSV)
    xy = np.stack([R_EARTH * np.radians(db.Longitude - lon0) * math.cos(math.radians(lat0)),
                   R_EARTH * np.radians(db.Latitude - lat0)], 1)
    G, Cc = [], []
    with torch.no_grad():
        for i in range(0, len(db), 32):
            x = torch.stack([m._prepare(DB_CSV.parent / f) for f in db.file_name[i:i + 32]]).float()
            f4 = bb.features(x)
            G.append(F.normalize(bb.classifier(bb.avgpool(f4)), dim=1))
            Cc.append(F.normalize(F.adaptive_avg_pool2d(f4, GRID).flatten(2).transpose(1, 2), dim=-1))
            print(f"  features {min(i + 32, len(db))}/{len(db)}", end="\r")
    print()
    G, Cc = torch.cat(G), torch.cat(Cc)
    g, c = G.numpy().astype(np.float64), Cc.numpy().astype(np.float64)
    D = np.linalg.norm(xy[:, None] - xy[None], axis=-1)

    # floor: 5th percentile of s1 of own photos' cells (leave-station-out), fixed in advance
    mask = PA.neighbour_mask(*GRID)
    s1 = np.concatenate([PA.cell_best(c[i], c[D[i] > EXCL], mask).max(1) for i in range(len(xy))])
    floor = float(np.percentile(s1, PCT))
    print(f"floor (p{PCT} of own cells' s1) = {floor:.4f}")

    # k, T: leave-station-out on own photos, whole-image descriptor
    sim = g @ g.T; best = None
    for k in KS:
        for T in TS:
            e = []
            for i in range(len(xy)):
                ok = np.where(D[i] > EXCL)[0]; s = sim[i, ok]; top = np.argsort(-s)[:k]
                w = np.exp((s[top] - s[top].max()) / T); w /= w.sum()
                e.append(np.linalg.norm(w @ xy[ok[top]] - xy[i]))
            if best is None or np.mean(e) < best[0]:
                best = (np.mean(e), k, T)
    _, k, T = best
    print(f"chosen k={k}, T={T} (leave-station-out mean {best[0]:.2f} m)")

    OUT.mkdir()
    cfg_new = {"backbone": cfg["backbone"], "origin": cfg["origin"], "scale_m": S, "centers_m": cfg["centers_m"],
               "db_size": len(db), "k": k, "T": T, "grid": list(GRID), "floor": round(floor, 6), "min_keep": MIN_KEEP}
    src = (HERE / "model_knn_mask.py").read_text(encoding="utf-8")
    block = ("# >>> CONFIG (filled in automatically by build_knn_mask_submission.py) >>>\nCONFIG = " + repr(cfg_new)
             + "\n# <<< CONFIG <<<")
    (OUT / "model.py").write_text(re.sub(r"# >>> CONFIG.*?# <<< CONFIG <<<", lambda _: block, src, flags=re.S), encoding="utf-8")
    shutil.copy(SRC / "preprocess.py", OUT / "preprocess.py")
    sd = dict(m.model.state_dict())
    sd["db_feat"] = G.float().contiguous(); sd["db_xy"] = torch.tensor(xy / S, dtype=torch.float32)
    sd["db_cells"] = Cc.half().contiguous()
    torch.save(sd, OUT / "model.pt")
    print("written", OUT)

    # self-test through the submission's own code
    sub = load(OUT / "model.py", "knn_mask_sub", OUT / "model.pt")
    sa = pd.read_csv(SAMP / "metadata.csv"); paths = [SAMP / f for f in sa.file_name]
    truth = sa[["Latitude", "Longitude"]].values
    e_new = hav(truth, np.array(sub.predict(paths))); e_old = hav(truth, np.array(m.predict(paths)))
    with torch.no_grad():
        kept = sub.model.keep_cells(sub.model.backbone.features(torch.stack([sub._prepare(p) for p in paths]))).sum(1).tolist()
    print("\nself-test on 10 course samples (error m):  D_all region output | knn_mask submission | cells kept /9")
    for f, a, b, kk in zip(sa.file_name, e_old, e_new, kept):
        print(f"  {f:14s} {a:7.1f}  {b:7.1f}   {kk}")
    print(f"  mean           {e_old.mean():7.2f}  {e_new.mean():7.2f}")
    print(f"  median         {np.median(e_old):7.2f}  {np.median(e_new):7.2f}")


if __name__ == "__main__":
    main()
