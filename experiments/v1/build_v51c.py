"""Build submission_v51c/model.pt = submission_v5c/model.pt + 'summer' database (foliage / grass recoloured to
September green with v1/season_db.py's summer()): db_feat_summer (ConvNeXt whole-image descriptor, float16) and
db_salad_summer (int8 + per-row scale), computed with v5c's dequantised weights exactly as at test time.
model.py / preprocess.py must already be in submission_v51c.
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe build_v51c.py
"""
import importlib.util, sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
DST = ROOT / "submission_v51c"; DB_CSV = ROOT / "dataset_all" / "train.csv"
sys.path.insert(0, str(HERE))
from season_db import summer   # noqa: E402
from build_v5c import q8       # noqa: E402


def main():
    sd = torch.load(ROOT / "submission_v5c" / "model.pt", map_location="cpu")
    n, dim = sd["db_feat"].shape
    sd["db_feat_summer"] = torch.zeros(n, dim, dtype=torch.float16)
    sd["db_salad_summer_q8"] = torch.zeros(n, 8448, dtype=torch.int8); sd["db_salad_summer_s8"] = torch.zeros(n, 1, dtype=torch.float16)
    torch.save(sd, DST / "model.pt")
    spec = importlib.util.spec_from_file_location("v51c", DST / "model.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    m = mod.Model(DST / "model.pt").eval(); net = m.model                     # dequantised (int8 -> float) weights
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); net.to(dev); bb = net.backbone
    db = pd.read_csv(DB_CSV)
    imgs = [summer(ImageOps.exif_transpose(Image.open(DB_CSV.parent / f)).convert("RGB")) for f in db.file_name]
    C, S = [], []
    with torch.no_grad():
        for i in range(0, len(imgs), 16):
            x = torch.stack([m._prepare(im) for im in imgs[i:i + 16]]).float().to(dev)
            C.append(F.normalize(bb.classifier(bb.avgpool(bb.features(x))).float(), dim=1).cpu())
            xs = torch.stack([mod.salad_input(im) for im in imgs[i:i + 16]]).to(dev)
            S.append(F.normalize(net.salad(xs).float(), dim=1).cpu())
    sd["db_feat_summer"] = torch.cat(C).half()
    sd["db_salad_summer_q8"], sd["db_salad_summer_s8"] = q8(torch.cat(S), (1,))
    torch.save(sd, DST / "model.pt"); mod.Model(DST / "model.pt")
    print(f"submission_v51c/model.pt {(DST / 'model.pt').stat().st_size / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
