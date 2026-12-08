"""Build submission_v6/ (model.py, preprocess.py, model.pt):
  - model.py = v1/v6_src/model_template.py with CONFIG['jpeg_bytes'] updated for the 320-px own-photo JPEGs
  - weights: submission_v5/model.pt (float16, unquantised) + DINOv2-S (Meta checkpoint) -> every matrix listed by the
    model's q8_names stored as int8 + per-output-channel scale; db_cells / db_salad int8 + per-row scale
  - own photos as grey JPEG, long edge 320, quality 85 (LoFTR 320 for normal photos, 256 resized on the fly)
  - VLAD (64 words, PCA 256) fitted on the 1080 own photos with the submission's own (int8-dequantised) DINOv2-S at 322,
    db_vlad computed the same way as at test time.
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe build_v6.py
"""
import importlib.util, io, re, shutil, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
SRC, DST = HERE / "v6_src", ROOT / "submission_v6"
DINO_CKPT = ROOT / "dinov2_env" / "torch_home" / "hub" / "checkpoints" / "dinov2_vits14_pretrain.pth"
DB_CSV = ROOT / "dataset_all" / "train.csv"
sys.path.insert(0, str(HERE))
from build_v5c import q8           # noqa: E402
from dino_vlad import kmeans, vlad  # noqa: E402


def main():
    DST.mkdir(exist_ok=False)
    db = pd.read_csv(DB_CSV)
    blobs = []
    for f in db.file_name:
        im = ImageOps.exif_transpose(Image.open(DB_CSV.parent / f)).convert("L"); s = 320 / max(im.size)
        if s < 1:
            im = im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.BICUBIC)
        b = io.BytesIO(); im.save(b, "JPEG", quality=85); blobs.append(b.getvalue())
    off = np.concatenate([[0], np.cumsum([len(b) for b in blobs])])
    txt = (SRC / "model_template.py").read_text(encoding="utf-8")
    txt, n = re.subn(r"'jpeg_bytes': \d+", f"'jpeg_bytes': {int(off[-1])}", txt); assert n == 1
    (DST / "model.py").write_text(txt, encoding="utf-8"); shutil.copy(SRC / "preprocess.py", DST / "preprocess.py")

    spec = importlib.util.spec_from_file_location("v6", DST / "model.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    net = mod.Model(Path("__no_weights__")).model
    full = torch.load(ROOT / "submission_v5" / "model.pt", map_location="cpu")
    full.update({"dino." + k: v.half() for k, v in torch.load(DINO_CKPT, map_location="cpu").items()})
    full["db_jpeg"] = torch.from_numpy(np.frombuffer(b"".join(blobs), dtype=np.uint8).copy())
    full["db_jpeg_off"] = torch.from_numpy(off.astype(np.int64))
    out = {}
    expected = set(net.state_dict().keys()) - set(net.q8_names)
    for k in expected:
        if k in full:
            out[k] = full[k]
    for i, k in enumerate(net.q8_names):
        w = full[k]; out[f"q8w_{i}"], out[f"q8s_{i}"] = q8(w, tuple(range(1, w.dim())))
    out["db_cells_q8"], out["db_cells_s8"] = q8(full["db_cells"], (2,))
    out["db_salad_q8"], out["db_salad_s8"] = q8(full["db_salad"], (1,))
    for k in ("vlad_centroids", "vlad_mu", "vlad_pca_q8", "vlad_pca_s8", "db_vlad"):
        out[k] = net.state_dict()[k].clone()
    missing = expected - set(out); assert not missing, missing
    torch.save(out, DST / "model.pt")

    m = mod.Model(DST / "model.pt").eval(); net = m.model                 # dequantised weights
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); dino = net.dino.to(dev)
    tok = []
    with torch.no_grad():
        for f in db.file_name:
            x = mod.dino_input(ImageOps.exif_transpose(Image.open(DB_CSV.parent / f)).convert("RGB"))[None].to(dev)
            tok.append(F.normalize(dino.forward_features(x)["x_norm_patchtokens"][0].float(), dim=1).cpu())
    torch.manual_seed(0)
    C = kmeans(torch.cat([t[torch.randperm(len(t))[:100]] for t in tok]), mod.VLAD_K)
    V = torch.stack([vlad(t, C) for t in tok]).numpy(); mu = V.mean(0)
    _, _, Vt = np.linalg.svd(V - mu, full_matrices=False)
    out["vlad_centroids"] = C.float(); out["vlad_mu"] = torch.tensor(mu, dtype=torch.float32)
    out["vlad_pca_q8"], out["vlad_pca_s8"] = q8(torch.tensor(Vt[:mod.VLAD_DIMS]), (1,))
    torch.save(out, DST / "model.pt")
    m = mod.Model(DST / "model.pt").eval(); net = m.model
    with torch.no_grad():
        out["db_vlad"] = torch.stack([net.vlad_embed(t) for t in tok]).half()
    torch.save(out, DST / "model.pt"); mod.Model(DST / "model.pt")
    print(f"submission_v6/model.pt {(DST / 'model.pt').stat().st_size / 2**20:.1f} MB "
          f"(photos {off[-1] / 2**20:.1f} MB, {len(net.q8_names)} int8 matrices)")


if __name__ == "__main__":
    main()
