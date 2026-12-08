"""Build submission_loftr/ (model.py, preprocess.py, model.pt) from
  submission_knn_mask (weights, CONFIG), v1/loftr_submission_template.py, v1/loftr_vendor_src.py (torch-only LoFTR),
  the LoFTR outdoor weights (../loftr_env/torch_home) and the 1080 own photos (grey JPEG, long edge LONG).
All float32 tensors are stored as float16 (load_state_dict copies them back into float32), except positions.
Reads the sources, never changes them.
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe build_loftr_submission.py --long 256 --m 30 [--gate 5] [--k 30]
"""
import argparse, io, re, shutil, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC, DST = ROOT / "submission_knn_mask", ROOT / "submission_loftr"
DB_CSV = ROOT / "dataset_all" / "train.csv"
CKPT = ROOT / "loftr_env" / "torch_home" / "hub" / "checkpoints" / "loftr_outdoor.ckpt"
Q = 85


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--long", type=int, required=True); ap.add_argument("--m", type=int, required=True)
    ap.add_argument("--gate", type=int, default=5); ap.add_argument("--k", type=int, default=30)
    a = ap.parse_args()
    DST.mkdir(exist_ok=False)
    sys.path.insert(0, str(HERE))
    from loftr_vendor_src import LOFTR_SRC

    # weights
    sd = torch.load(SRC / "model.pt", map_location="cpu")
    lf = torch.load(CKPT, map_location="cpu")["state_dict"]
    lf = {k.replace("matcher.", "", 1): v for k, v in lf.items()}
    out = dict(sd)
    out.update({"loftr." + k: v for k, v in lf.items()})
    out = {k: (v.half() if v.dtype == torch.float32 and k not in ("db_xy", "centers") else v) for k, v in out.items()}
    db = pd.read_csv(DB_CSV)
    blobs = []
    for f in db.file_name:
        im = ImageOps.exif_transpose(Image.open(DB_CSV.parent / f)).convert("L")
        s = a.long / max(im.size)
        if s < 1:
            im = im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.BICUBIC)
        b = io.BytesIO(); im.save(b, "JPEG", quality=Q); blobs.append(b.getvalue())
    off = np.concatenate([[0], np.cumsum([len(b) for b in blobs])])
    out["db_jpeg"] = torch.from_numpy(np.frombuffer(b"".join(blobs), dtype=np.uint8).copy())
    out["db_jpeg_off"] = torch.from_numpy(off.astype(np.int64))
    torch.save(out, DST / "model.pt")

    # model.py
    cfg = eval(re.search(r"CONFIG = (\{.*\})", (SRC / "model.py").read_text(encoding="utf-8")).group(1))
    cfg.update({"jpeg_bytes": int(off[-1]), "loftr_long": a.long, "loftr_min_inliers": a.m,
                "gate_max_kept": a.gate, "shortlist": a.k})
    txt = (HERE / "loftr_submission_template.py").read_text(encoding="utf-8")
    txt = txt.replace("CONFIG = None", "CONFIG = " + repr(cfg))
    txt = txt.replace("LOFTR_SRC = None  # <<LOFTR_SRC>>", "LOFTR_SRC = " + repr(LOFTR_SRC))
    (DST / "model.py").write_text(txt, encoding="utf-8")

    # preprocess.py: same as submission_kpv's, grey image at LONG
    p = (ROOT / "submission_kpv" / "preprocess.py").read_text(encoding="utf-8")
    p = re.sub(r"SIFT_LONG = 512 .*", f"SIFT_LONG = {a.long}                      # long edge of the grey image used by LoFTR", p)
    p = p.replace("(long edge 512)", f"(long edge {a.long})")
    (DST / "preprocess.py").write_text(p, encoding="utf-8")
    print(f"submission_loftr: model.pt {(DST / 'model.pt').stat().st_size / 2**20:.1f} MB "
          f"(photos {off[-1] / 2**20:.1f} MB), long {a.long}, m {a.m}, gate kept <= {a.gate}, shortlist {a.k}")


if __name__ == "__main__":
    main()
