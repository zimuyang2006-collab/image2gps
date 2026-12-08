"""Build submission_dino_v4/model.pt from submission_dino_v3/model.pt with everything DINOv2-based redone at 322:
db_dino (CLS), VLAD vocabulary (64 words, k-means on 100 random patch tokens of each of the 1080 own photos), VLAD PCA
(256 dims, float16) and db_vlad -- all with the submission's own float16-rounded DINOv2 and its vlad_embed().
model.py / preprocess.py must already be in submission_dino_v4.
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe build_dino_v4.py
"""
import importlib.util, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
DST = ROOT / "submission_dino_v4"; DB_CSV = ROOT / "dataset_all" / "train.csv"
sys.path.insert(0, str(HERE))
from dino_vlad import kmeans, vlad   # noqa: E402


def main():
    sd = torch.load(ROOT / "submission_dino_v3" / "model.pt", map_location="cpu")
    torch.save(sd, DST / "model.pt")
    spec = importlib.util.spec_from_file_location("v4", DST / "model.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    assert mod.DINO_LONG == 322
    m = mod.Model(DST / "model.pt").eval(); net = m.model
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); dino = net.dino.to(dev)
    db = pd.read_csv(DB_CSV); cls, tok = [], []
    with torch.no_grad():
        for f in db.file_name:
            x = mod.dino_input(ImageOps.exif_transpose(Image.open(DB_CSV.parent / f)).convert("RGB"))[None].to(dev)
            o = dino.forward_features(x)
            cls.append(F.normalize(o["x_norm_clstoken"][0].float(), dim=0).cpu())
            tok.append(F.normalize(o["x_norm_patchtokens"][0].float(), dim=1).cpu())
    torch.manual_seed(0)
    C = kmeans(torch.cat([t[torch.randperm(len(t))[:100]] for t in tok]), mod.VLAD_K)
    V = torch.stack([vlad(t, C) for t in tok]).numpy(); mu = V.mean(0)
    _, _, Vt = np.linalg.svd(V - mu, full_matrices=False)
    sd["db_dino"] = torch.stack(cls)
    sd["vlad_centroids"] = C.float(); sd["vlad_mu"] = torch.tensor(mu, dtype=torch.float32)
    sd["vlad_pca"] = torch.tensor(Vt[:mod.VLAD_DIMS], dtype=torch.float16)
    net.load_state_dict(sd); net.to("cpu")
    with torch.no_grad():
        sd["db_vlad"] = torch.stack([net.vlad_embed(t) for t in tok])
    torch.save(sd, DST / "model.pt")
    mod.Model(DST / "model.pt")
    print(f"submission_dino_v4/model.pt {(DST / 'model.pt').stat().st_size / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
