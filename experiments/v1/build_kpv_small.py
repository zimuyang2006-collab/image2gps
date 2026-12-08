"""Build submission_kpv_small/ = submission_kpv with a smaller model.pt:
  - all float32 weights stored as float16 (load_state_dict copies them back into the float32 parameters)
  - the 1080 own photos stored as GREY JPEG (quality Q, same 384x512 size; SIFT only uses grey anyway)
model.py / preprocess.py are copied unchanged from submission_kpv except CONFIG["jpeg_bytes"].
Reads submission_kpv, never changes it.  Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe build_kpv_small.py
"""
import io, re, shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC, DST = ROOT / "submission_kpv", ROOT / "submission_kpv_small"
DB_CSV = ROOT / "dataset_all" / "train.csv"
Q = 85


def main():
    DST.mkdir(exist_ok=False)
    sd = torch.load(SRC / "model.pt", map_location="cpu")
    out = {k: (v.half() if v.dtype == torch.float32 and k not in ("db_xy", "centers") else v)
           for k, v in sd.items() if k not in ("db_jpeg", "db_jpeg_off")}
    db = pd.read_csv(DB_CSV)
    blobs = []
    for f in db.file_name:
        im = ImageOps.exif_transpose(Image.open(DB_CSV.parent / f)).convert("L")
        b = io.BytesIO(); im.save(b, "JPEG", quality=Q); blobs.append(b.getvalue())
    off = np.concatenate([[0], np.cumsum([len(b) for b in blobs])])
    out["db_jpeg"] = torch.from_numpy(np.frombuffer(b"".join(blobs), dtype=np.uint8).copy())
    out["db_jpeg_off"] = torch.from_numpy(off.astype(np.int64))
    torch.save(out, DST / "model.pt")
    txt = (SRC / "model.py").read_text(encoding="utf-8")
    txt = re.sub(r"'jpeg_bytes': \d+", f"'jpeg_bytes': {int(off[-1])}", txt)
    (DST / "model.py").write_text(txt, encoding="utf-8")
    shutil.copy(SRC / "preprocess.py", DST / "preprocess.py")
    print(f"model.pt {(DST / 'model.pt').stat().st_size / 2**20:.1f} MB (grey JPEG q{Q}: {off[-1] / 2**20:.1f} MB)")


if __name__ == "__main__":
    main()
