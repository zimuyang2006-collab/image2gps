"""Build submission_v61/ (model.py, preprocess.py, model.pt) from submission_v6:
  - model.py = v1/v61_src/model_template.py (jpeg_bytes = v6's), preprocess.py unchanged from v6
  - SALAD ViT-B 2-D matrices: 4-bit asymmetric, groups of 64 (from submission_v5's float16 weights), two values per byte
  - all other int8 weights, photos, VLAD, db_cells, db_vlad copied from submission_v6/model.pt
  - db_salad recomputed with the 4-bit SALAD exactly as at test time (int8 + per-row scale)
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe build_v61.py
"""
import importlib.util, re, shutil, sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
SRC, V6, DST = HERE / "v61_src", ROOT / "submission_v6", ROOT / "submission_v61"
DB_CSV = ROOT / "dataset_all" / "train.csv"
sys.path.insert(0, str(HERE))
from build_v5c import q8   # noqa: E402


def load_mod(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


def q4pack(w, g):
    o, i = w.shape
    x = w.float().reshape(o, i // g, g); lo, hi = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
    s = ((hi - lo) / 15).clamp(min=1e-8).half(); lo = lo.half()
    q = torch.round((x - lo.float()) / s.float()).clamp(0, 15).to(torch.uint8).reshape(o, i)
    return q[:, 0::2] | (q[:, 1::2] << 4), s[..., 0], lo[..., 0]


def main():
    DST.mkdir(exist_ok=False)
    sd6 = torch.load(V6 / "model.pt", map_location="cpu")
    txt = (SRC / "model_template.py").read_text(encoding="utf-8")
    txt, n = re.subn(r"'jpeg_bytes': \d+", f"'jpeg_bytes': {sd6['db_jpeg'].numel()}", txt); assert n == 1
    (DST / "model.py").write_text(txt, encoding="utf-8"); shutil.copy(SRC / "preprocess.py", DST / "preprocess.py")

    net6 = load_mod(V6 / "model.py", "v6").Model(Path("__no_weights__")).model
    mod = load_mod(DST / "model.py", "v61"); net = mod.Model(Path("__no_weights__")).model
    j6 = {k: j for j, k in enumerate(net6.q8_names)}
    fp = torch.load(ROOT / "submission_v5" / "model.pt", map_location="cpu")
    out = {}
    for k in net.state_dict():
        if not k.startswith(("q8w_", "q8s_", "q4w_", "q4s_", "q4z_")) and k not in net.q8_names + net.q4_names:
            out[k] = sd6[k]
    for i, k in enumerate(net.q8_names):
        out[f"q8w_{i}"], out[f"q8s_{i}"] = sd6[f"q8w_{j6[k]}"], sd6[f"q8s_{j6[k]}"]
    for i, k in enumerate(net.q4_names):
        out[f"q4w_{i}"], out[f"q4s_{i}"], out[f"q4z_{i}"] = q4pack(fp[k], mod.Q4_GROUP)
    exp = set(net.state_dict()) - set(net.q8_names) - set(net.q4_names)
    assert set(out) == exp, (exp ^ set(out))
    torch.save(out, DST / "model.pt")

    m = mod.Model(DST / "model.pt").eval(); net = m.model                 # dequantised (4-bit SALAD)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); sal = net.salad.to(dev)
    db = pd.read_csv(DB_CSV); S = []
    with torch.no_grad():
        for i in range(0, len(db), 16):
            xs = torch.stack([mod.salad_input(ImageOps.exif_transpose(Image.open(DB_CSV.parent / f)).convert("RGB"))
                              for f in db.file_name[i:i + 16]]).to(dev)
            S.append(F.normalize(sal(xs).float(), dim=1).cpu())
    S = torch.cat(S); old = sd6["db_salad_q8"].float() * sd6["db_salad_s8"].float()
    print(f"db_salad cos (4-bit vs v6 int8): mean {(F.normalize(old, dim=1) * S).sum(1).mean():.4f}")
    out["db_salad_q8"], out["db_salad_s8"] = q8(S, (1,))
    torch.save(out, DST / "model.pt"); mod.Model(DST / "model.pt")
    print(f"submission_v61/model.pt {(DST / 'model.pt').stat().st_size / 2**20:.1f} MB "
          f"({len(net.q4_names)} 4-bit, {len(net.q8_names)} int8 matrices)")


if __name__ == "__main__":
    main()
