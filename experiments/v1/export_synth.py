"""Save the synthetic pasted-object photos used by loftr_synth_calib.py / loftr_v2_experiments.py (same RandomState(1)
paste on the same 100 own photos) to report_materials/results/synthetic_queries/, named
  <nn>_<own photo>_kept<k>_<gated|notgated>_<object>.jpg     (kept = 3x3 cells knn_mask keeps; gated = kept <= 5)
plus index.csv. Read-only otherwise.  Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe export_synth.py
"""
import importlib.util, math, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
SUB = ROOT / "submission_knn_mask"; DB_CSV = ROOT / "dataset_all" / "train.csv"; OBJ = ROOT / "insert_objects"
OUT = ROOT / "report_materials" / "results" / "synthetic_queries"
SKIP = {"car_05.jpg", "house_01.jpg", "fence_02.jpg"}; N_OWN, GATE = 100, 5


def main():
    spec = importlib.util.spec_from_file_location("knn_mask_sub", SUB / "model.py")
    mod = importlib.util.module_from_spec(spec); sys.modules["knn_mask_sub"] = mod; spec.loader.exec_module(mod)
    sub = mod.Model(SUB / "model.pt").eval(); net = sub.model
    db = pd.read_csv(DB_CSV); paths = [DB_CSV.parent / f for f in db.file_name]
    objp = [p for p in sorted(OBJ.glob("*.jpg")) if p.name not in SKIP]
    objs = [Image.open(p).convert("RGB") for p in objp]
    own_idx = np.random.RandomState(0).choice(len(db), N_OWN, replace=False)
    rng = np.random.RandomState(1); OUT.mkdir(exist_ok=False); rows = []
    for n, i in enumerate(own_idx):
        im = ImageOps.exif_transpose(Image.open(paths[i])).convert("RGB"); W, H = im.size
        area = rng.uniform(0.40, 0.70); k = rng.randint(len(objs)); o = objs[k]; ar = o.width / o.height
        h = int(np.clip(math.sqrt(area * W * H / ar), 0.3 * H, H)); w = int(np.clip(h * ar, 0.3 * W, W))
        x0 = rng.randint(0, W - w + 1); y0 = rng.randint(int(0.2 * (H - h)), H - h + 1)
        im.paste(o.resize((w, h), Image.BICUBIC), (x0, y0))
        with torch.no_grad():
            kept = int(net.keep_cells(net.backbone.features(sub._prepare(im)[None].float())).sum())
        name = f"{n:02d}_{Path(db.file_name[i]).stem}_kept{kept}_{'gated' if kept <= GATE else 'notgated'}_{objp[k].stem}.jpg"
        im.save(OUT / name, quality=92)
        rows.append(dict(file=name, own_photo=db.file_name[i], object=objp[k].name, kept_cells=kept,
                         gated=kept <= GATE, covered_frac=round(w * h / (W * H), 2)))
    pd.DataFrame(rows).to_csv(OUT / "index.csv", index=False)
    print(f"saved {len(rows)} to {OUT}; gated {sum(r['gated'] for r in rows)}")


if __name__ == "__main__":
    main()
