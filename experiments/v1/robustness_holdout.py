"""Robustness of the submitted pipeline to distribution shifts (the course says the test set includes such cases).
Model  : submission_abl_C_224 (= v7 / v8 method) with its database reduced to the 984 holdout-train photos
         (the 14 holdout stations removed); built into the scratch folder, run on the GPU through eval_v7_gpu's patch.
Queries: the 96 holdout photos, each under one shift at a time (applied to the original photo, before preprocess.py):
  clean, rot90 (phone sideways), tilt 10 deg, crop 70 % (zoom-like), landscape crop (4:3 band), dark x0.4,
  bright x1.6, blur, grayscale, JPEG q15, mirror, low-res (long edge 128).
Output: report_materials/results/robustness_holdout.txt
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe robustness_holdout.py <scratch_dir>
"""
import io, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import build_v7 as B        # noqa: E402
import eval_v7_gpu as G     # noqa: E402

OUT = ROOT / "report_materials" / "results" / "robustness_holdout.txt"


def subset(sd, keep):
    sd = dict(sd); keep = list(keep)
    for k in ("db_feat", "db_xy", "db_cells_q8", "db_cells_s8", "db_salad_q8", "db_salad_s8", "db_vlad"):
        sd[k] = sd[k][keep].clone()
    off, jp = sd["db_jpeg_off"], sd["db_jpeg"]
    blobs = [jp[int(off[i]):int(off[i + 1])] for i in keep]
    sd["db_jpeg"] = torch.cat(blobs)
    sd["db_jpeg_off"] = torch.cat([torch.zeros(1, dtype=torch.int64), torch.cumsum(torch.tensor([len(b) for b in blobs]), 0)])
    return sd


def jpeg(im, q):
    b = io.BytesIO(); im.save(b, "JPEG", quality=q); return Image.open(io.BytesIO(b.getvalue())).convert("RGB")


def crop_frac(im, f):
    w, h = im.size; cw, ch = int(w * f), int(h * f)
    return im.crop(((w - cw) // 2, (h - ch) // 2, (w + cw) // 2, (h + ch) // 2))


def land(im):
    w, h = im.size; ch = int(w * 3 / 4)
    return im.crop((0, (h - ch) // 2, w, (h + ch) // 2))


SHIFTS = {
    "clean": lambda im: im,
    "rot90 (sideways)": lambda im: im.rotate(90, expand=True),
    "tilt 10 deg": lambda im: crop_frac(im.rotate(10, resample=Image.BICUBIC), 0.8),
    "crop 70% (zoom)": lambda im: crop_frac(im, 0.7).resize(im.size, Image.BICUBIC),
    "landscape 4:3 band": land,
    "dark x0.4": lambda im: ImageEnhance.Brightness(im).enhance(0.4),
    "bright x1.6": lambda im: ImageEnhance.Brightness(im).enhance(1.6),
    "blur r3": lambda im: im.filter(ImageFilter.GaussianBlur(3)),
    "grayscale": lambda im: ImageOps.grayscale(im).convert("RGB"),
    "jpeg q15": lambda im: jpeg(im, 15),
    "mirror": ImageOps.mirror,
    "low-res 128": lambda im: im.resize((im.width * 128 // max(im.size), im.height * 128 // max(im.size)), Image.BILINEAR),
}


def main():
    scr = G.SCR / "robust_sub"; scr.mkdir(exist_ok=True)
    old = pd.read_csv(ROOT / "dataset_all" / "train.csv"); name2i = {Path(f).name: i for i, f in enumerate(old.file_name)}
    keep = [name2i[Path(f).name] for f in pd.read_csv(ROOT / "dataset_holdout" / "train.csv").file_name]
    va = pd.read_csv(ROOT / "dataset_holdout" / "val.csv")
    sd = subset(torch.load(B.C_DIR / "model.pt", map_location="cpu"), keep)
    (scr / "model.py").write_text(B.model_text(sd, 7), encoding="utf-8"); torch.save(sd, scr / "model.pt")
    m = G.gpu_model(scr, "robust")
    imgs = [ImageOps.exif_transpose(Image.open(ROOT / "dataset_holdout" / f)).convert("RGB") for f in va.file_name]
    truth = va[["Latitude", "Longitude"]].values
    lines = [f"robustness on the holdout split (96 queries, database 984), method = submission C / v7 / v8", ""]
    base = None
    for name, fn in SHIFTS.items():
        e, t = G.run(m, [fn(im) for im in imgs], truth)
        if base is None:
            base = e
        lines.append(f"{name:20s} {G.stats(e)} | worse than clean by >25 m: {int(((e - base) > 25).sum())} photos")
        print(lines[-1], flush=True)
        OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
