"""Build submission_v8c/ = v8 with the 12-01 GPS labels corrected by the earlier database (own photos only).
For every 12-01 group (station): if any of its photos is recognised for sure by the earlier database (v7, best LoFTR
inliers >= STRONG; from v1/check_new_labels.py), the whole group gets the median of v7's predicted positions of those
photos as its label (the 11-21..11-30 labels agree with the course samples there). Groups the earlier database does not
recognise (new places) keep their own GPS. Nothing is dropped.
Also writes dataset_all3/train_v8c.csv (labels as used). Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe build_v8c.py
"""
import sys, zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import build_v7 as B   # noqa: E402

STRONG = 50
DB3 = ROOT / "dataset_all3" / "train.csv"; DST = ROOT / "submission_v8c"


def main():
    DST.mkdir(exist_ok=False)
    db = pd.read_csv(DB3); n_old = len(pd.read_csv(ROOT / "dataset_all" / "train.csv")); n2 = len(pd.read_csv(B.DB2))
    chk = pd.read_csv(ROOT / "report_materials" / "results" / "check_new_labels.csv")
    assert list(chk.file_name) == list(db.file_name[n2:])
    lab = db.copy(); moved = []
    for st, g in chk.groupby("station"):
        s = g[g.best_inliers >= STRONG]
        if len(s):
            la, lo = s.pred_lat.median(), s.pred_lon.median()
            idx = n2 + g.index.values
            old = lab.loc[idx[0], ["Latitude", "Longitude"]].values.astype(float)
            lab.loc[idx, "Latitude"], lab.loc[idx, "Longitude"] = la, lo
            moved.append(float(B_hav(old, np.array([la, lo]))))
    lab.to_csv(DB3.parent / "train_v8c.csv", index=False, float_format="%.8f")
    nf7, nf8 = torch.load(HERE / "v7_newfeats.pt"), torch.load(HERE / "v8_newfeats.pt")
    nf = {k: (nf7[k] + nf8[k]) if isinstance(nf7[k], list) else torch.cat([nf7[k], nf8[k]]) for k in nf7}
    new = lab.iloc[n_old:].reset_index(drop=True)
    sd_c = torch.load(B.C_DIR / "model.pt", map_location="cpu")
    cfg = B.load_module(B.C_DIR / "model.py", "c224cfg8c").CONFIG
    sd = B.assemble(sd_c, nf, range(len(new)), B.to_xy(new.Latitude, new.Longitude, cfg))
    txt = B.model_text(sd, 7).replace("# v7 = submission_abl_C_224 + re-shot photos in the database (v1/build_v7.py)",
                                      "# v8c = submission_abl_C_224 + re-shot photos of 11-30 and 12-01 (12-01 labels corrected "
                                      "by the earlier database) in the database (v1/build_v8c.py)")
    (DST / "model.py").write_text(txt, encoding="utf-8")
    (DST / "preprocess.py").write_bytes((B.C_DIR / "preprocess.py").read_bytes())
    torch.save(sd, DST / "model.pt")
    B.load_module(DST / "model.py", "v8c").Model(DST / "model.pt")
    with zipfile.ZipFile(f"{DST}.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in ("model.py", "preprocess.py", "model.pt"):
            z.write(DST / f, f)
    mv = np.array(moved)
    print(f"relabelled groups {len(mv)} of {chk.station.nunique()} (photos "
          f"{int(chk.station.isin([s for s, g in chk.groupby('station') if (g.best_inliers >= STRONG).any()]).sum())}); "
          f"label moved: median {np.median(mv):.1f} m, max {mv.max():.1f} m, > 10 m: {int((mv > 10).sum())} groups")
    print(f"submission_v8c: db {sd['db_xy'].shape[0]} photos, zip {Path(f'{DST}.zip').stat().st_size / 2**20:.1f} MB")


def B_hav(a, b):
    a, b = np.radians(a), np.radians(b)
    h = np.sin((b[0] - a[0]) / 2) ** 2 + np.cos(a[0]) * np.cos(b[0]) * np.sin((b[1] - a[1]) / 2) ** 2
    return 2 * 6371000.0 * np.arcsin(np.sqrt(h))


if __name__ == "__main__":
    main()
