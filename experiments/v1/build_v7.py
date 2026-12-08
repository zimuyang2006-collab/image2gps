"""Build submission_v7/ = submission_abl_C_224 (LB 12.68 m, the current compliant version) + the re-shot photos in the
database (dataset_all2/train.csv: the 1080 old rows unchanged, then the new ones).
Every database entry of a new photo is computed exactly the way the old entries of C were made, with C's own
(dequantised) weights:
  db_feat / db_cells : ConvNeXt on the photo squashed to 224 x 224 (whole-image descriptor, 3 x 3 cells; cells int8 per row)
  db_salad           : SALAD on the photo squashed to 224 x 224 (int8 per row)            (as build_ablation.py, C)
  db_vlad            : DINOv2-S patch tokens at long edge 322 -> C's VLAD vocabulary / PCA  (as build_v6.py)
  db_jpeg            : grey JPEG, long edge 320, quality 85                                  (as build_v6.py)
  db_xy              : station label in C's metric frame / 50 m
model.py = C's model.py with CONFIG db_size / jpeg_bytes updated and SHORT_ALL = SHORT (default 7; argument 10 for 10).
Also saves v1/v7_newfeats.pt (the new rows) for v1/eval_v7.py.
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe build_v7.py [shortlist]
"""
import importlib.util, io, math, re, sys, zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
C_DIR, DB2 = ROOT / "submission_abl_C_224", ROOT / "dataset_all2" / "train.csv"
sys.path.insert(0, str(HERE))
from build_v5c import q8   # noqa: E402

R_EARTH = 6371000.0
K_LINE = "SHORT_ALL, MIN_INL_ALL, SHORT_GATED, MIN_INL_GATED = 7, 20, 30, 15"


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


def jpeg320(img):
    im = img.convert("L"); s = 320 / max(im.size)
    if s < 1:
        im = im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.BICUBIC)
    b = io.BytesIO(); im.save(b, "JPEG", quality=85); return b.getvalue()


@torch.no_grad()
def new_feats(files, base):
    """Database rows for `files` (paths relative to dataset_all2/), computed with C's own weights."""
    mod = load_module(C_DIR / "model.py", "c224"); pre = load_module(C_DIR / "preprocess.py", "c224p")
    m = mod.Model(C_DIR / "model.pt").eval(); net = m.model
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); net.to(dev); bb = net.backbone
    G, Cc, S, V, J = [], [], [], [], []
    for f in files:
        img = ImageOps.exif_transpose(Image.open(base / f)).convert("RGB")
        x = pre._TF(img)[None].to(dev)
        f4 = bb.features(x)
        G.append(F.normalize(bb.classifier(bb.avgpool(f4)).float(), dim=1).cpu())
        Cc.append(F.normalize(F.adaptive_avg_pool2d(f4, (3, 3)).flatten(2).transpose(1, 2).float(), dim=-1).cpu())
        S.append(F.normalize(net.salad(x).float(), dim=1).cpu())
        t = net.dino.forward_features(mod.dino_input(img)[None].to(dev))["x_norm_patchtokens"][0]
        V.append(net.vlad_embed(F.normalize(t.float(), dim=1)).cpu()[None])
        J.append(jpeg320(img))
    cq, cs = q8(torch.cat(Cc), (2,)); sq, ss = q8(torch.cat(S), (1,))
    return dict(db_feat=torch.cat(G).half(), db_cells_q8=cq, db_cells_s8=cs, db_salad_q8=sq, db_salad_s8=ss,
                db_vlad=torch.cat(V).half(), jpegs=J)


def to_xy(lat, lon, cfg):
    lat0, lon0 = cfg["origin"]
    return torch.tensor(np.stack([R_EARTH * np.radians(np.asarray(lon) - lon0) * math.cos(math.radians(lat0)),
                                  R_EARTH * np.radians(np.asarray(lat) - lat0)], 1) / cfg["scale_m"], dtype=torch.float32)


def assemble(sd_c, nf, sel, xy_new):
    """C's state dict + the new rows `sel` (indices into nf) -> new state dict."""
    sd = dict(sd_c); sel = list(sel)
    for k in ("db_feat", "db_cells_q8", "db_cells_s8", "db_salad_q8", "db_salad_s8", "db_vlad"):
        sd[k] = torch.cat([sd_c[k], nf[k][sel].to(sd_c[k].dtype)])
    sd["db_xy"] = torch.cat([sd_c["db_xy"], xy_new[sel].to(sd_c["db_xy"].dtype)])
    blobs = [nf["jpegs"][i] for i in sel]
    off_old = sd_c["db_jpeg_off"]; extra = np.cumsum([len(b) for b in blobs]).astype(np.int64)
    sd["db_jpeg"] = torch.cat([sd_c["db_jpeg"], torch.from_numpy(np.frombuffer(b"".join(blobs), np.uint8).copy())])
    sd["db_jpeg_off"] = torch.cat([off_old, off_old[-1] + torch.from_numpy(extra)])
    return sd


def model_text(sd, short):
    txt = (C_DIR / "model.py").read_text(encoding="utf-8")
    txt = txt.replace("# ABLATION submission_abl_C_224 (v1/build_ablation.py)\n",
                      "# v7 = submission_abl_C_224 + re-shot photos in the database (v1/build_v7.py)\n", 1)
    txt, n1 = re.subn(r"'db_size': \d+", f"'db_size': {sd['db_xy'].shape[0]}", txt)
    txt, n2 = re.subn(r"'jpeg_bytes': \d+", f"'jpeg_bytes': {sd['db_jpeg'].numel()}", txt)
    assert n1 == 1 and n2 == 1 and txt.count(K_LINE) == 1
    return txt.replace(K_LINE, K_LINE.replace("= 7,", f"= {short},"))


def main():
    short = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    dst = ROOT / ("submission_v7" if short == 7 else f"submission_v7_k{short}"); dst.mkdir(exist_ok=False)
    db = pd.read_csv(DB2); old = pd.read_csv(ROOT / "dataset_all" / "train.csv")
    assert (db.file_name[:len(old)].values == old.file_name.values).all()
    new = db.iloc[len(old):].reset_index(drop=True)
    cache = HERE / "v7_newfeats.pt"
    if cache.exists():
        nf = torch.load(cache)
    else:
        nf = new_feats(list(new.file_name), DB2.parent); nf["file_name"] = list(new.file_name); torch.save(nf, cache)
    assert nf["file_name"] == list(new.file_name)
    sd_c = torch.load(C_DIR / "model.pt", map_location="cpu")
    cfg = load_module(C_DIR / "model.py", "c224cfg").CONFIG
    sd = assemble(sd_c, nf, range(len(new)), to_xy(new.Latitude, new.Longitude, cfg))
    (dst / "model.py").write_text(model_text(sd, short), encoding="utf-8")
    (dst / "preprocess.py").write_bytes((C_DIR / "preprocess.py").read_bytes())
    torch.save(sd, dst / "model.pt")
    load_module(dst / "model.py", "v7").Model(dst / "model.pt")         # loads with matching shapes
    with zipfile.ZipFile(f"{dst}.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in ("model.py", "preprocess.py", "model.pt"):
            z.write(dst / f, f)
    print(f"{dst.name}: db {sd['db_xy'].shape[0]} photos, model.pt {(dst / 'model.pt').stat().st_size / 2**20:.1f} MB, "
          f"zip {Path(f'{dst}.zip').stat().st_size / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
