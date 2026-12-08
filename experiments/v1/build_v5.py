"""Build submission_v5/ (ConvNeXt + SALAD retrieval, LoFTR multi-photo rule):
  model.py      = v1/v5_src/model_template.py with SALAD_SRC (the SALAD repo's models/aggregators/salad.py) inserted
  preprocess.py = v1/v5_src/preprocess.py
  model.pt      = submission_dino_v45/model.pt without the DINOv2-S / VLAD entries, plus the SALAD checkpoint
                  (backbone.model.* -> salad.vit.*, aggregator.* -> salad.agg.*, float16) and db_salad (float16),
                  computed with the float16-rounded weights exactly as at test time.
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe build_v5.py
"""
import importlib.util, shutil
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
SRC, BASE, DST = HERE / "v5_src", ROOT / "submission_dino_v45", ROOT / "submission_v5"
SALAD_PY = ROOT / "vpr_env" / "torch_home" / "hub" / "serizba_salad_main" / "models" / "aggregators" / "salad.py"
CKPT = ROOT / "vpr_env" / "checkpoints" / "dino_salad.ckpt"
DB_CSV = ROOT / "dataset_all" / "train.csv"


def main():
    DST.mkdir(exist_ok=False)
    txt = (SRC / "model_template.py").read_text(encoding="utf-8")
    assert "SALAD_SRC = None  # <<SALAD_SRC>>" in txt
    sal_src = "# SALAD aggregator, from github.com/serizba/salad (GPL-3.0); Sinkhorn helpers adapted from OpenGlue (MIT).\n" \
              + SALAD_PY.read_text(encoding="utf-8")
    (DST / "model.py").write_text(txt.replace("SALAD_SRC = None  # <<SALAD_SRC>>", "SALAD_SRC = " + repr(sal_src)),
                                  encoding="utf-8")
    shutil.copy(SRC / "preprocess.py", DST / "preprocess.py")

    sd = torch.load(BASE / "model.pt", map_location="cpu")
    sd = {k: v for k, v in sd.items() if not (k.startswith("dino.") or k in ("db_dino", "vlad_centroids", "vlad_mu",
                                                                               "vlad_pca", "db_vlad"))}
    ck = torch.load(CKPT, map_location="cpu"); ck = ck.get("state_dict", ck)
    for k, v in ck.items():
        nk = k.replace("backbone.model.", "salad.vit.", 1) if k.startswith("backbone.model.") else \
            k.replace("aggregator.", "salad.agg.", 1) if k.startswith("aggregator.") else None
        if nk:
            sd[nk] = v.half() if v.is_floating_point() else v
    sd["db_salad"] = torch.zeros(1080, 8448, dtype=torch.float16)
    torch.save(sd, DST / "model.pt")

    spec = importlib.util.spec_from_file_location("v5", DST / "model.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    m = mod.Model(DST / "model.pt").eval()                       # strict load: all keys must match
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); sal = m.model.salad.to(dev)
    db = pd.read_csv(DB_CSV); D = []
    with torch.no_grad():
        for i in range(0, len(db), 16):
            x = torch.stack([mod.salad_input(ImageOps.exif_transpose(Image.open(DB_CSV.parent / f)).convert("RGB"))
                             for f in db.file_name[i:i + 16]]).to(dev)
            D.append(F.normalize(sal(x).float(), dim=1).cpu())
    sd["db_salad"] = torch.cat(D).half()
    torch.save(sd, DST / "model.pt")
    mod.Model(DST / "model.pt")
    print(f"submission_v5/model.pt {(DST / 'model.pt').stat().st_size / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
