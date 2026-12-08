"""Build submission_v62_224/ from submission_v61: model.py = v1/v62_src/model_template.py (jpeg_bytes = v6.1's),
preprocess.py = v1/v62_src/preprocess.py (224 x 224 only); model.pt = v6.1's with db_salad recomputed by the 4-bit SALAD
on the database photos squashed to 224 x 224 exactly like the test images (torchvision Resize((224, 224))).
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe build_v62.py
"""
import importlib.util, re, shutil, sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
SRC, V61, DST = HERE / "v62_src", ROOT / "submission_v61", ROOT / "submission_v62_224"
DB_CSV = ROOT / "dataset_all" / "train.csv"
sys.path.insert(0, str(HERE))
from build_v5c import q8   # noqa: E402


def main():
    DST.mkdir(exist_ok=False)
    sd = torch.load(V61 / "model.pt", map_location="cpu")
    txt = (SRC / "model_template.py").read_text(encoding="utf-8")
    txt, n = re.subn(r"'jpeg_bytes': \d+", f"'jpeg_bytes': {sd['db_jpeg'].numel()}", txt); assert n == 1
    (DST / "model.py").write_text(txt, encoding="utf-8"); shutil.copy(SRC / "preprocess.py", DST / "preprocess.py")
    torch.save(sd, DST / "model.pt")
    spec = importlib.util.spec_from_file_location("v62", DST / "model.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    spec2 = importlib.util.spec_from_file_location("v62p", DST / "preprocess.py")
    pre = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(pre)
    m = mod.Model(DST / "model.pt").eval(); net = m.model                 # dequantised (4-bit SALAD)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); sal = net.salad.to(dev)
    db = pd.read_csv(DB_CSV); S = []
    with torch.no_grad():
        for i in range(0, len(db), 32):
            xs = torch.stack([pre._TF(ImageOps.exif_transpose(Image.open(DB_CSV.parent / f)).convert("RGB"))
                              for f in db.file_name[i:i + 32]]).to(dev)
            S.append(F.normalize(sal(xs).float(), dim=1).cpu())
    sd["db_salad_q8"], sd["db_salad_s8"] = q8(torch.cat(S), (1,))
    torch.save(sd, DST / "model.pt"); mod.Model(DST / "model.pt")
    print(f"submission_v62_224/model.pt {(DST / 'model.pt').stat().st_size / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
