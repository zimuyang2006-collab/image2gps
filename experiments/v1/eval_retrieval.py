"""Holdout evaluation of a trained run: region-head output vs. whole-image kNN vs. knn_mask retrieval.

Database = the photos the run was trained on (default dataset_holdout/train.csv, 984 own photos).
Query sets (never trained on, never in the database):
  holdout  dataset_holdout/val.csv            96 own photos, 14 whole stations (see dataset_holdout/README.txt)
  samples  5190 final template/train/metadata.csv   the 10 course sample photos (Sept 2024, iPhone 13)
Methods, all with FIXED settings (nothing is tuned here):
  (a) region head   the run's own output (softmax over the 40 region centres, as Model.predict)
  (b) kNN           whole-image descriptor (L2-normalised, after backbone.classifier LayerNorm), top k=10
                    database photos, softmax((s - s_max)/T) weights, T=0.1
  (c) knn_mask      as submission_knn_mask: stage4 7x7 map cut into 3x3 cells; a query cell is "never seen"
                    if its best cosine similarity s1 to the database cells (neighbouring positions only) is below
                    floor = 5th percentile of s1 of the database photos' own cells, leave-station-out (photos
                    within 2.5 m excluded); at least 2 cells kept; the kept area is averaged into one descriptor
                    (same LayerNorm), matched as in (b) with k=10, T=0.1.
Errors are haversine metres (leaderboard metric). Nothing existing is modified; output files are new
(a suffix is added instead of overwriting):  <run-dir>/eval_retrieval.txt  and
report_materials/results/eval_retrieval_<run folder name>.txt
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe eval_retrieval.py --run-dir runs\\D_ho
          (from v3):  ..\\.venv5190\\Scripts\\python.exe ..\\v1\\eval_retrieval.py --run-dir runs\\D_ho_aug
"""
import argparse, importlib.util, math, sys
sys.dont_write_bytecode = True
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import patch_vote_all as PA          # numpy helpers: to_xy, neighbour_mask, cell_best
import novelty_vote2 as NV           # numpy helpers: cell_area, keep_floor

R_EARTH = 6371000.0
GRID, PCT, EXCL, MIN_KEEP, K, T, FM = (3, 3), 5, 2.5, 2, 10, 0.1, 7


# ---------------- numpy-only helpers ----------------
def from_xy(xy, origin):
    """inverse of PA.to_xy: local metres (east, north) -> [lat, lon]."""
    lat0, lon0 = origin
    xy = np.asarray(xy, dtype=np.float64)
    lat = lat0 + np.degrees(xy[..., 1] / R_EARTH)
    lon = lon0 + np.degrees(xy[..., 0] / (R_EARTH * math.cos(math.radians(lat0))))
    return np.stack([lat, lon], -1)


def hav(a, b):
    """haversine distance (m) between rows of [lat, lon] arrays."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    p1, p2 = np.radians(a[:, 0]), np.radians(b[:, 0]); dl = np.radians(b[:, 1] - a[:, 1])
    h = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def knn_pos(fq, fdb, xydb, k=K, temp=T):
    """softmax((s - s_max)/temp)-weighted mean position of the k most similar database photos."""
    s = fdb @ fq; idx = np.argsort(-s, kind="stable")[:k]
    w = np.exp((s[idx] - s[idx].max()) / temp)
    return (w / w.sum()) @ xydb[idx]


def leave_station_out_s1(cells, xydb, mask, excl=EXCL):
    """s1 of every database cell against all database photos more than `excl` m away -> flat array."""
    D = np.linalg.norm(xydb[:, None] - xydb[None], axis=-1)
    return np.concatenate([PA.cell_best(cells[i], cells[D[i] > excl], mask).max(1) for i in range(len(xydb))])


def kept_area(s1, floor, area, min_keep=MIN_KEEP):
    """s1 [P] -> (keep [P] bool, 0/1 map [n,n] of the kept cells' feature-map area)."""
    keep = NV.keep_floor(s1, floor, min_keep)
    return keep, np.clip(area[keep].sum(0), 0, 1)


def summary(e):
    e = np.asarray(e)
    return f"mean {e.mean():7.2f}  median {np.median(e):7.2f}  max {e.max():7.2f}  >25m {int((e > 25).sum()):3d}/{len(e)}"


def new_path(p):
    """p if it does not exist, else p with _2, _3, ... before the suffix (never overwrite)."""
    p = Path(p); i = 2; q = p
    while q.exists():
        q = p.with_name(f"{p.stem}_{i}{p.suffix}"); i += 1
    return q
# ---------------- end helpers ----------------


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", required=True, help="run folder with model.py + model.pt, e.g. runs\\D_ho")
    ap.add_argument("--db-csv", default=str(ROOT / "dataset_holdout" / "train.csv"))
    ap.add_argument("--holdout-csv", default=str(ROOT / "dataset_holdout" / "val.csv"))
    ap.add_argument("--samples-csv", default=str(ROOT / "5190 final template" / "train" / "metadata.csv"))
    ap.add_argument("--bs", type=int, default=32)
    a = ap.parse_args()

    import pandas as pd
    import torch
    import torch.nn.functional as F

    run = Path(a.run_dir).resolve()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = "run_model_" + run.name.replace("-", "_")
    spec = importlib.util.spec_from_file_location(name, run / "model.py")
    mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod)
    m = mod.Model(run / "model.pt").eval(); m.model.to(dev)
    cfg, bb = m.cfg, m.model.backbone
    origin, S_M = cfg["origin"], cfg["scale_m"]

    @torch.no_grad()
    def extract(paths, query=False):
        out = {"g": [], "c": [], "f4": [], "head": []}
        for i in range(0, len(paths), a.bs):
            x = torch.stack([m._prepare(p) for p in paths[i:i + a.bs]]).float().to(dev)
            f4 = bb.features(x)
            out["g"].append(F.normalize(bb.classifier(bb.avgpool(f4)), dim=1).cpu())
            out["c"].append(F.normalize(F.adaptive_avg_pool2d(f4, GRID).flatten(2).transpose(1, 2), dim=-1).cpu())
            if query:
                out["f4"].append(f4.cpu())
                pos, logits = m.model(x)                       # (a) exactly as Model.predict
                if cfg.get("head") == "cls" and cfg.get("output") == "median":
                    pos = mod.weighted_geometric_median(m.model.centers, logits.softmax(-1), pos)
                out["head"].append(m.to_latlon(pos.cpu()))
            print(f"  {min(i + a.bs, len(paths))}/{len(paths)}", end="\r")
        print()
        res = {k: torch.cat(v) for k, v in out.items() if v}
        for k in ("g", "c"):
            res[k] = res[k].numpy().astype(np.float64)
        if query:
            res["head"] = res["head"].numpy().astype(np.float64)
        return res

    @torch.no_grad()
    def masked_desc(f4, area):
        """f4 [768,7,7], area [7,7] 0/1 -> L2-normalised descriptor of that area only (same LayerNorm)."""
        am = torch.tensor(area, dtype=f4.dtype)
        pooled = ((f4 * am).sum((1, 2), keepdim=True) / am.sum()).unsqueeze(0).to(dev)
        return F.normalize(bb.classifier(pooled), dim=1)[0].cpu().numpy().astype(np.float64)

    def read(csv):
        csv = Path(csv).resolve(); df = pd.read_csv(csv)
        return df, [csv.parent / f for f in df.file_name], df[["Latitude", "Longitude"]].values.astype(np.float64)

    db_df, db_paths, db_ll = read(a.db_csv)
    xydb = PA.to_xy(db_ll[:, 0], db_ll[:, 1], origin)
    print(f"device {dev}; database {len(db_df)} photos"); db = extract(db_paths)
    mask, area = PA.neighbour_mask(*GRID), NV.cell_area(*GRID, FM)
    print("floor: leave-station-out s1 of database cells ...")
    s1_db = leave_station_out_s1(db["c"], xydb, mask)
    floor = float(np.percentile(s1_db, PCT))

    L = [f"=== eval_retrieval: run {run.name}  ({run}) ===",
         f"database {Path(a.db_csv).resolve()}  ({len(db_df)} photos)   device {dev}",
         f"origin {origin}  backbone {cfg.get('backbone')}  head {cfg.get('head')}  K={len(cfg.get('centers_m', []))}",
         f"fixed settings: k={K}, T={T}; knn_mask grid {GRID[0]}x{GRID[1]} spatial, floor = p{PCT} of database s1 "
         f"(leave-station-out {EXCL} m) = {floor:.4f}, min {MIN_KEEP} cells kept",
         "database s1: " + " ".join(f"p{p}={np.percentile(s1_db, p):.3f}" for p in (1, 5, 10, 20, 50)), ""]
    names = ["(a) region head", "(b) kNN k10 T0.1", "(c) knn_mask k10 T0.1"]
    sets = [("holdout (own photos, whole stations held out)", a.holdout_csv),
            ("10 course samples (Sept 2024)", a.samples_csv)]
    per_sample = None
    for title, csv in sets:
        df, paths, ll = read(csv)
        print(f"queries: {title} ({len(df)})"); q = extract(paths, query=True)
        pred = {n: [] for n in names}; kept, s1q = [], []
        for i in range(len(df)):
            pred[names[0]].append(q["head"][i])
            pred[names[1]].append(from_xy(knn_pos(q["g"][i], db["g"], xydb), origin))
            s1 = PA.cell_best(q["c"][i], db["c"], mask).max(1); s1q.append(s1)
            keep, am = kept_area(s1, floor, area)
            kept.append(int(keep.sum()))
            pred[names[2]].append(from_xy(knn_pos(masked_desc(q["f4"][i], am), db["g"], xydb), origin))
        err = {n: hav(ll, np.array(p)) for n, p in pred.items()}
        s1q = np.concatenate(s1q)
        L.append(f"--- {title}: {len(df)} photos; cells kept mean {np.mean(kept):.2f}/9; "
                 f"query cells below floor {100 * (s1q < floor).mean():.1f}% ---")
        for n in names:
            L.append(f"  {n:24s} {summary(err[n])}")
        L.append("")
        if len(df) <= 20:
            per_sample = (df, err, kept)
    if per_sample is not None:
        df, err, kept = per_sample
        L.append("--- per sample error (m) ---")
        L.append(f"  {'file':14s} {'head':>7s} {'kNN':>7s} {'knn_mask':>9s}  cells kept /9")
        for i, f in enumerate(df.file_name):
            L.append(f"  {str(f):14s} {err[names[0]][i]:7.1f} {err[names[1]][i]:7.1f} {err[names[2]][i]:9.1f}  {kept[i]}")
        L.append("")
    L += ["Main row: (c) knn_mask. Compare runs on BOTH query sets.",
          "Caveat: own photos (Nov 21-24 2026, one phone) have no season change, so the holdout measures general",
          "retrieval quality between nearby spots, not cross-season robustness; the 10 samples are few (8 from one spot).",
          "Note: train.py saves the epoch with the best val error = the holdout's region-head error (mild optimistic bias)."]
    text = "\n".join(L); print("\n" + text)
    p1 = new_path(run / "eval_retrieval.txt")
    p2 = new_path(ROOT / "report_materials" / "results" / f"eval_retrieval_{run.name}.txt")
    for p in (p1, p2):
        with open(p, "x", encoding="utf-8") as fh:
            fh.write(text + "\n")
        print("written", p)


if __name__ == "__main__":
    main()
