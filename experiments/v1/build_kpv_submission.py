"""Build submission_kpv/model.pt = submission_knn_mask/model.pt + the 1080 own photos' JPEG bytes (dataset_all order).
Also writes jpeg_bytes into submission_kpv/model.py's CONFIG. Reads submission_knn_mask, never changes it.
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe build_kpv_submission.py
"""
import math, re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC, DST = ROOT / "submission_knn_mask", ROOT / "submission_kpv"
DB_CSV = ROOT / "dataset_all" / "train.csv"


def main():
    sd = torch.load(SRC / "model.pt", map_location="cpu")
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    db = pd.read_csv(DB_CSV)
    # check the stored positions are in dataset_all order
    src_txt = (SRC / "model.py").read_text(encoding="utf-8")
    cfg = eval(re.search(r"CONFIG = (\{.*\})", src_txt).group(1))
    lat0, lon0 = cfg["origin"]
    xy = np.stack([6371000.0 * np.radians(db.Longitude - lon0) * math.cos(math.radians(lat0)),
                   6371000.0 * np.radians(db.Latitude - lat0)], 1)
    err = np.abs(sd["db_xy"].double().numpy() * cfg["scale_m"] - xy).max()
    assert err < 0.5, f"database order mismatch ({err:.2f} m)"
    blobs = [(DB_CSV.parent / f).read_bytes() for f in db.file_name]
    off = np.concatenate([[0], np.cumsum([len(b) for b in blobs])])
    sd = dict(sd)
    sd["db_jpeg"] = torch.from_numpy(np.frombuffer(b"".join(blobs), dtype=np.uint8).copy())
    sd["db_jpeg_off"] = torch.from_numpy(off.astype(np.int64))
    torch.save(sd, DST / "model.pt")

    txt = (DST / "model.py").read_text(encoding="utf-8")
    m = re.search(r"CONFIG = (\{.*\})", txt)
    new_cfg = eval(m.group(1)); new_cfg["jpeg_bytes"] = int(off[-1])
    txt = txt[:m.start(1)] + repr(new_cfg) + txt[m.end(1):]
    txt = txt.replace("filled in automatically by build_knn_mask_submission.py", "filled in by build_knn_mask_submission.py + build_kpv_submission.py")
    (DST / "model.py").write_text(txt, encoding="utf-8")
    print(f"wrote {DST / 'model.pt'}: {(DST / 'model.pt').stat().st_size / 2**20:.1f} MB, jpeg bytes {off[-1]}, order check {err:.3f} m")


if __name__ == "__main__":
    main()
