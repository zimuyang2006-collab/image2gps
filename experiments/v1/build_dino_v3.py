"""Build submission_dino_v3/model.pt = submission_dino_v2/model.pt + VLAD buffers:
vlad_centroids / vlad_mu / vlad_pca (first 256 PCA rows, float16) from v1/dino_vlad448_k64.npz (fitted on all 1080
own photos), and db_vlad recomputed for the 1080 own photos with the submission's own (float16-rounded) DINOv2 and
vlad_embed(), exactly as at test time. model.py / preprocess.py must already be in submission_dino_v3.
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe build_dino_v3.py
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
DST = ROOT / "submission_dino_v3"; DB_CSV = ROOT / "dataset_all" / "train.csv"


def main():
    sd = torch.load(ROOT / "submission_dino_v2" / "model.pt", map_location="cpu")
    z = np.load(HERE / "dino_vlad448_k64.npz")
    sd["vlad_centroids"] = torch.tensor(z["centroids"], dtype=torch.float32)
    sd["vlad_mu"] = torch.tensor(z["mu"], dtype=torch.float32)
    sd["vlad_pca"] = torch.tensor(z["pca"][:256], dtype=torch.float16)
    sd["db_vlad"] = torch.zeros(1080, 256)
    torch.save(sd, DST / "model.pt")
    spec = importlib.util.spec_from_file_location("v3", DST / "model.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    m = mod.Model(DST / "model.pt").eval(); net = m.model
    db = pd.read_csv(DB_CSV); emb = []
    with torch.no_grad():
        for f in db.file_name:
            x = mod.dino_input(ImageOps.exif_transpose(Image.open(DB_CSV.parent / f)).convert("RGB"))[None]
            emb.append(net.vlad_embed(net.dino.forward_features(x)["x_norm_patchtokens"][0]))
    sd["db_vlad"] = torch.stack(emb)
    torch.save(sd, DST / "model.pt")
    mod.Model(DST / "model.pt")
    print(f"submission_dino_v3/model.pt {(DST / 'model.pt').stat().st_size / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
