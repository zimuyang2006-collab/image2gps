"""Build submission_v8/ = submission_abl_C_224 + ALL re-shot photos (11-30 and 12-01) in the database
(dataset_all3/train.csv: the 1080 original rows unchanged, then 197 of 11-30, then 279 of 12-01).
Same method and parameters as v7 (v1/build_v7.py); the 12-01 rows are computed with C's own weights exactly like v7's
(cached in v1/v8_newfeats.pt), the 11-30 rows come from v1/v7_newfeats.pt.
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe build_v8.py
"""
import sys, zipfile
from pathlib import Path

import pandas as pd
import torch

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import build_v7 as B   # noqa: E402

DB3 = ROOT / "dataset_all3" / "train.csv"; DST = ROOT / "submission_v8"


def main():
    DST.mkdir(exist_ok=False)
    db = pd.read_csv(DB3); n_old = len(pd.read_csv(ROOT / "dataset_all" / "train.csv")); n2 = len(pd.read_csv(B.DB2))
    assert (db.file_name[:n2].values == pd.read_csv(B.DB2).file_name.values).all()
    nf7 = torch.load(HERE / "v7_newfeats.pt"); assert nf7["file_name"] == list(db.file_name[n_old:n2])
    cache = HERE / "v8_newfeats.pt"; new8 = list(db.file_name[n2:])
    if cache.exists():
        nf8 = torch.load(cache)
    else:
        nf8 = B.new_feats(new8, DB3.parent); nf8["file_name"] = new8; torch.save(nf8, cache)
    assert nf8["file_name"] == new8
    nf = {k: (nf7[k] + nf8[k]) if isinstance(nf7[k], list) else torch.cat([nf7[k], nf8[k]]) for k in nf7}
    new = db.iloc[n_old:].reset_index(drop=True)
    sd_c = torch.load(B.C_DIR / "model.pt", map_location="cpu")
    cfg = B.load_module(B.C_DIR / "model.py", "c224cfg8").CONFIG
    sd = B.assemble(sd_c, nf, range(len(new)), B.to_xy(new.Latitude, new.Longitude, cfg))
    txt = B.model_text(sd, 7).replace("# v7 = submission_abl_C_224 + re-shot photos in the database (v1/build_v7.py)",
                                      "# v8 = submission_abl_C_224 + re-shot photos of 11-30 and 12-01 in the database (v1/build_v8.py)")
    (DST / "model.py").write_text(txt, encoding="utf-8")
    (DST / "preprocess.py").write_bytes((B.C_DIR / "preprocess.py").read_bytes())
    torch.save(sd, DST / "model.pt")
    B.load_module(DST / "model.py", "v8").Model(DST / "model.pt")
    with zipfile.ZipFile(f"{DST}.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in ("model.py", "preprocess.py", "model.pt"):
            z.write(DST / f, f)
    print(f"submission_v8: db {sd['db_xy'].shape[0]} photos, model.pt {(DST / 'model.pt').stat().st_size / 2**20:.1f} MB, "
          f"zip {Path(f'{DST}.zip').stat().st_size / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
