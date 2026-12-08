"""GPU evaluation of v7 (results -> report_materials/results/eval_v7_gpu.txt). The submission's own model.py is run on the
GPU through a patched copy written to the scratch folder (tensors moved to cuda, .numpy() via .cpu(); TF32 off).
  check : C on the 10 course samples must give the known CPU result (4.47 m)
  1.    : C (old 1080-photo database) on the 197 new photos (another day = the leaderboard situation)
  2.    : v7 and C on the 10 course samples
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe eval_v7_gpu.py [scratch_dir]
"""
import importlib.util, sys, tempfile, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
OUT = ROOT / "report_materials" / "results" / "eval_v7_gpu.txt"
SCR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.gettempdir())
DEV = torch.device("cuda")
torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
LOG = []
PATCH = [
    ("        return torch.from_numpy(grey.astype(np.float32) / 255.0)[None, None]",
     "        return torch.from_numpy(grey.astype(np.float32) / 255.0)[None, None].to(_DEV)"),
    ('bi = out["batch_indexes"][keep].numpy()', 'bi = out["batch_indexes"][keep].cpu().numpy()'),
    ('p0, p1 = out["keypoints0"][keep].numpy(), out["keypoints1"][keep].numpy()',
     'p0, p1 = out["keypoints0"][keep].cpu().numpy(), out["keypoints1"][keep].cpu().numpy()'),
    ("x = torch.stack([self._prepare(s) for s in batch]).float()",
     "x = torch.stack([self._prepare(s) for s in batch]).float().to(_DEV)"),
    ("torch.stack([self._salad_x(s).float() for s in batch[i:i + 16]])",
     "torch.stack([self._salad_x(s).float() for s in batch[i:i + 16]]).to(_DEV)"),
    ("torch.stack([dx[b] for b in ids])", "torch.stack([dx[b] for b in ids]).to(_DEV)"),
    ("w = torch.tensor(wv / wv.sum(), dtype=self.model.db_xy.dtype)",
     "w = torch.tensor(wv / wv.sum(), dtype=self.model.db_xy.dtype, device=_DEV)"),
]


def log(s=""):
    print(s, flush=True); LOG.append(s); OUT.write_text("\n".join(LOG) + "\n", encoding="utf-8")


def gpu_model(sub_dir, name):
    txt = (sub_dir / "model.py").read_text(encoding="utf-8")
    for a, b in PATCH:
        assert txt.count(a) == 1, a; txt = txt.replace(a, b)
    txt = txt.replace("\nR_EARTH = 6371000.0\n", "\nR_EARTH = 6371000.0\n_DEV = torch.device('cuda')\n", 1)
    p = SCR / f"{name}_gpu_model.py"; p.write_text(txt, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    m = mod.Model(sub_dir / "model.pt").eval(); m.model.dequantize(); m._dq_done = True
    m.model.to(DEV); m.model.db_jpeg = m.model.db_jpeg.cpu(); m.model.db_jpeg_off = m.model.db_jpeg_off.cpu()
    return m


def hav(a, b):
    a, b = np.radians(np.asarray(a, float)), np.radians(np.asarray(b, float))
    h = np.sin((b[:, 0] - a[:, 0]) / 2) ** 2 + np.cos(a[:, 0]) * np.cos(b[:, 0]) * np.sin((b[:, 1] - a[:, 1]) / 2) ** 2
    return 2 * 6371000.0 * np.arcsin(np.sqrt(h))


@torch.no_grad()
def run(m, paths, truth):
    t = time.time(); p = []
    for i in range(0, len(paths), 16):
        p += m.predict(paths[i:i + 16])
    return hav(truth, p), time.time() - t


def stats(e):
    return (f"mean {e.mean():6.2f} m | median {np.median(e):5.2f} | <10 m {np.mean(e < 10) * 100:4.0f}% | "
            f"> 25 m {int((e > 25).sum())} photos")


def main():
    sa_dir = ROOT / "5190 final template" / "train"; sa = pd.read_csv(sa_dir / "metadata.csv")
    sp, st = [sa_dir / f for f in sa.file_name], sa[["Latitude", "Longitude"]].values
    mC = gpu_model(ROOT / "submission_abl_C_224", "cgpu")
    e, t = run(mC, sp, st)
    log(f"check: C on the 10 course samples (GPU) {e.mean():.2f} m (CPU: 4.47 m)  [{t:.1f} s]")

    db = pd.read_csv(ROOT / "dataset_all2" / "train.csv"); ph = pd.read_csv(ROOT / "dataset_all2" / "photos.csv")
    old_n = len(pd.read_csv(ROOT / "dataset_all" / "train.csv")); new = db.iloc[old_n:].reset_index(drop=True)
    paths = [ROOT / "dataset_all2" / f for f in new.file_name]; truth = new[["Latitude", "Longitude"]].values
    e1, t = run(mC, paths, truth)
    log(f"1. C (old database) on {len(paths)} new photos (taken 11-30, {ph.station.values[old_n:].max() - ph.station.values[old_n:].min() + 1} groups): "
        f"{stats(e1)}  [{t:.0f} s]")
    pd.DataFrame({"file_name": new.file_name, "err_C_m": e1.round(2)}).to_csv(
        ROOT / "report_materials" / "results" / "eval_v7_newphotos_C.csv", index=False)

    m7 = gpu_model(ROOT / "submission_v7", "v7gpu")
    e7, t = run(m7, sp, st)
    log(f"2. 10 course samples: v7 {e7.mean():.2f} m (C {e.mean():.2f} m)  [{t:.1f} s]")


if __name__ == "__main__":
    main()
