"""Build submission_v8b/ = submission_v8 without the 12-01 groups whose GPS label contradicts the earlier database
(drop list from v1/check_new_labels.py -> report_materials/results/check_new_labels.csv; own photos only).
Database = 1080 original + 197 of 11-30 + the kept 12-01 photos. Same method and parameters as v7 / v8.
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe build_v8b.py
"""
import sys, zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import build_v7 as B   # noqa: E402

DB3 = ROOT / "dataset_all3" / "train.csv"; DST = ROOT / "submission_v8b"


def main():
    DST.mkdir(exist_ok=False)
    db = pd.read_csv(DB3); n_old = len(pd.read_csv(ROOT / "dataset_all" / "train.csv")); n2 = len(pd.read_csv(B.DB2))
    chk = pd.read_csv(ROOT / "report_materials" / "results" / "check_new_labels.csv")
    assert list(chk.file_name) == list(db.file_name[n2:])
    nf7, nf8 = torch.load(HERE / "v7_newfeats.pt"), torch.load(HERE / "v8_newfeats.pt")
    nf = {k: (nf7[k] + nf8[k]) if isinstance(nf7[k], list) else torch.cat([nf7[k], nf8[k]]) for k in nf7}
    keep = np.r_[np.arange(n2 - n_old), (n2 - n_old) + np.where(~chk["drop"].values)[0]]
    new = db.iloc[n_old:].reset_index(drop=True)
    sd_c = torch.load(B.C_DIR / "model.pt", map_location="cpu")
    cfg = B.load_module(B.C_DIR / "model.py", "c224cfg8b").CONFIG
    sd = B.assemble(sd_c, nf, keep, B.to_xy(new.Latitude, new.Longitude, cfg))
    txt = B.model_text(sd, 7).replace("# v7 = submission_abl_C_224 + re-shot photos in the database (v1/build_v7.py)",
                                      "# v8b = submission_abl_C_224 + re-shot photos of 11-30 and 12-01 (12-01 groups with "
                                      "contradicting GPS removed) in the database (v1/build_v8b.py)")
    (DST / "model.py").write_text(txt, encoding="utf-8")
    (DST / "preprocess.py").write_bytes((B.C_DIR / "preprocess.py").read_bytes())
    torch.save(sd, DST / "model.pt")
    B.load_module(DST / "model.py", "v8b").Model(DST / "model.pt")
    with zipfile.ZipFile(f"{DST}.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in ("model.py", "preprocess.py", "model.pt"):
            z.write(DST / f, f)
    print(f"submission_v8b: db {sd['db_xy'].shape[0]} photos (dropped {int(chk['drop'].sum())}), "
          f"model.pt {(DST / 'model.pt').stat().st_size / 2**20:.1f} MB, zip {Path(f'{DST}.zip').stat().st_size / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
