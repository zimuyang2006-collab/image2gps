"""Leaderboard ablation of v6.2-224 (LB 14.38 m) against v6 (LB 12.15 m): three submissions, each = v6 + ONE change.
  submission_abl_A_rule : v6 + final rule max(m, 0.3*best), inliers**2         (model.py of v6.1, no 4-bit; v6 model.pt)
  submission_abl_B_int4 : v6 + SALAD ViT-B 4-bit (+ db_salad from it)         (v6.1 with the v6 rule 0.5 / 1)
  submission_abl_C_224  : v6 + 224-only inputs (un-squash to 3:4; SALAD 224)  (model.py of v6.2, no 4-bit, rule 0.5 / 1,
                          LoFTR minimum inliers 20 as v6; db_salad = int8 SALAD on the database squashed to 224 x 224)
Each folder gets model.py, preprocess.py, model.pt and a zip next to it.
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe build_ablation.py
"""
import importlib.util, shutil, sys, zipfile
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
V6, V61, V62 = ROOT / "submission_v6", ROOT / "submission_v61", ROOT / "submission_v62_224"
DB_CSV = ROOT / "dataset_all" / "train.csv"
sys.path.insert(0, str(HERE))
from build_v5c import q8   # noqa: E402

NO_Q4 = ('Q4_PREFIXES, Q4_GROUP = ("salad.vit.",), 64', 'Q4_PREFIXES, Q4_GROUP = (), 64')
OLD_RULE = ("SEL_RATIO_ALL, SEL_POW_ALL = 0.3, 2", "SEL_RATIO_ALL, SEL_POW_ALL = 0.5, 1")
M20 = ("SHORT_ALL, MIN_INL_ALL, SHORT_GATED, MIN_INL_GATED = 7, 25, 30, 15",
       "SHORT_ALL, MIN_INL_ALL, SHORT_GATED, MIN_INL_GATED = 7, 20, 30, 15")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


def make(name, src_model, src_pre, patches, pt):
    dst = ROOT / name; dst.mkdir(exist_ok=False)
    txt = src_model.read_text(encoding="utf-8")
    for a, b in patches:
        assert txt.count(a) == 1, (name, a); txt = txt.replace(a, b)
    txt = f'# ABLATION {name} (v1/build_ablation.py)\n' + txt
    (dst / "model.py").write_text(txt, encoding="utf-8"); shutil.copy(src_pre, dst / "preprocess.py")
    if isinstance(pt, Path):
        shutil.copy(pt, dst / "model.pt")
    else:
        torch.save(pt, dst / "model.pt")
    return dst


def finish(dst):
    mod = load(dst / "model.py", dst.name); mod.Model(dst / "model.pt")       # loads with matching keys
    with zipfile.ZipFile(f"{dst}.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in ("model.py", "preprocess.py", "model.pt"):
            z.write(dst / f, f)
    print(f"{dst.name}: model.pt {(dst / 'model.pt').stat().st_size / 2**20:.1f} MB, "
          f"zip {Path(f'{dst}.zip').stat().st_size / 2**20:.1f} MB", flush=True)


def main():
    finish(make("submission_abl_A_rule", V61 / "model.py", V61 / "preprocess.py", [NO_Q4], V6 / "model.pt"))
    finish(make("submission_abl_B_int4", V61 / "model.py", V61 / "preprocess.py", [OLD_RULE], V61 / "model.pt"))

    sd = torch.load(V6 / "model.pt", map_location="cpu")
    dst = make("submission_abl_C_224", V62 / "model.py", V62 / "preprocess.py", [NO_Q4, OLD_RULE, M20], sd)
    mod = load(dst / "model.py", "ablC"); pre = load(dst / "preprocess.py", "ablCp")
    net = mod.Model(dst / "model.pt").eval().model                          # v6's int8 SALAD, dequantised
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); sal = net.salad.to(dev)
    db = pd.read_csv(DB_CSV); S = []
    with torch.no_grad():
        for i in range(0, len(db), 32):
            xs = torch.stack([pre._TF(ImageOps.exif_transpose(Image.open(DB_CSV.parent / f)).convert("RGB"))
                              for f in db.file_name[i:i + 32]]).to(dev)
            S.append(F.normalize(sal(xs).float(), dim=1).cpu())
    sd["db_salad_q8"], sd["db_salad_s8"] = q8(torch.cat(S), (1,))
    torch.save(sd, dst / "model.pt"); finish(dst)


if __name__ == "__main__":
    main()
