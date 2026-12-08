"""Build submission_dino/ (model.py, preprocess.py, model.pt):
  model.py      = v1/dino_sub_src/model_template.py with the vendored DINOv2 source (v1/dino_vendor_src.py) inserted
  preprocess.py = v1/dino_sub_src/preprocess.py
  model.pt      = submission_loftr_v3/model.pt + DINOv2 ViT-S/14 weights (float16) + db_dino (CLS of the 1080 own
                  photos, computed with the float16-rounded weights exactly as at test time)
Reads its sources, never changes them.  Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe build_dino_submission.py
"""
import importlib.util, shutil, sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
SRC_DIR, BASE, DST = HERE / "dino_sub_src", ROOT / "submission_loftr_v3", ROOT / "submission_dino"
CKPT = ROOT / "dinov2_env" / "torch_home" / "hub" / "checkpoints" / "dinov2_vits14_pretrain.pth"
DB_CSV = ROOT / "dataset_all" / "train.csv"


def main():
    DST.mkdir(exist_ok=False)
    sys.path.insert(0, str(HERE))
    from dino_vendor_src import DINO_SRC
    txt = (SRC_DIR / "model_template.py").read_text(encoding="utf-8")
    assert "DINO_SRC = None  # <<DINO_SRC>>" in txt
    (DST / "model.py").write_text(txt.replace("DINO_SRC = None  # <<DINO_SRC>>", "DINO_SRC = " + repr(DINO_SRC)),
                                  encoding="utf-8")
    shutil.copy(SRC_DIR / "preprocess.py", DST / "preprocess.py")

    spec = importlib.util.spec_from_file_location("subdino", DST / "model.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    dino_sd = {k: v.half() if v.is_floating_point() else v for k, v in torch.load(CKPT, map_location="cpu").items()}
    dino = mod._dino_model(); dino.load_state_dict({k: v.float() for k, v in dino_sd.items()}); dino.eval()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); dino.to(dev)
    db = pd.read_csv(DB_CSV); feats = []
    with torch.no_grad():
        for f in db.file_name:
            x = mod.dino_input(ImageOps.exif_transpose(Image.open(DB_CSV.parent / f)).convert("RGB"))[None].to(dev)
            feats.append(F.normalize(dino.forward_features(x)["x_norm_clstoken"][0].float(), dim=0).cpu())
    sd = torch.load(BASE / "model.pt", map_location="cpu")
    sd.update({"dino." + k: v for k, v in dino_sd.items()})
    sd["db_dino"] = torch.stack(feats)
    torch.save(sd, DST / "model.pt")
    m = mod.Model(DST / "model.pt")                                   # strict load check
    print(f"submission_dino: model.pt {(DST / 'model.pt').stat().st_size / 2**20:.1f} MB, loads OK "
          f"({sum(p.numel() for p in m.parameters()) / 1e6:.1f} M parameters)")


if __name__ == "__main__":
    main()
