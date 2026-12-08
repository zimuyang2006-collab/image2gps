"""Label check of the 12-01 photos against the earlier database (own photos only; no course sample is used).
For every 12-01 photo, v7 (database = 1277 photos up to 11-30) predicts a position and we record the LoFTR inliers of
its best-verified database photo. A photo is SUSPECT when the earlier database recognises the scene for sure
(best inliers >= STRONG) but its own GPS label is more than DIFF_M away from that prediction. A 12-01 group (station)
is dropped when at least half of its photos are suspect. Photos the old database does not recognise (new places) are kept.
Outputs: report_materials/results/check_new_labels.csv (per photo) and check_new_labels_out.txt
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe check_new_labels.py <scratch_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import eval_v7_gpu as G   # noqa: E402

STRONG, DIFF_M = 50, 10.0
RES = ROOT / "report_materials" / "results"


def main():
    ph = pd.read_csv(ROOT / "dataset_all3" / "photos.csv"); n2 = len(pd.read_csv(ROOT / "dataset_all2" / "train.csv"))
    new = ph.iloc[n2:].reset_index(drop=True)
    m = G.gpu_model(ROOT / "submission_v7", "v7chk")
    best = []
    orig = m._inliers_batch

    def rec(fq, cands, L=320):
        r = orig(fq, cands, L); best.append(max(r) if r else 0); return r
    m._inliers_batch = rec
    pred = []
    for f in new.file_name:
        pred += m.predict([ROOT / "dataset_all3" / f])
    new["pred_diff_m"] = G.hav(new[["Latitude", "Longitude"]].values, np.array(pred)).round(2)
    new["pred_lat"], new["pred_lon"] = np.array(pred)[:, 0], np.array(pred)[:, 1]
    new["best_inliers"] = best
    new["suspect"] = (new.best_inliers >= STRONG) & (new.pred_diff_m > DIFF_M)
    g = new.groupby("station").agg(n=("suspect", "size"), suspect=("suspect", "sum"), diff=("pred_diff_m", "median"),
                                   inl=("best_inliers", "median"))
    drop = g[g.suspect * 2 >= g.n].index
    new["drop"] = new.station.isin(drop)
    new[["file_name", "station", "best_inliers", "pred_diff_m", "suspect", "drop", "pred_lat", "pred_lon"]].to_csv(
        RES / "check_new_labels.csv", index=False, float_format="%.8f")
    lines = [f"rule: suspect = best inliers >= {STRONG} and |label - v7 prediction| > {DIFF_M} m; drop group if >= half suspect",
             f"suspect photos {int(new.suspect.sum())}/{len(new)}; dropped groups {len(drop)} ({int(new['drop'].sum())} photos)",
             g.loc[drop].round(1).to_string()]
    (RES / "check_new_labels_out.txt").write_text("\n".join(lines) + "\n", encoding="utf-8"); print("\n".join(lines))


if __name__ == "__main__":
    main()
