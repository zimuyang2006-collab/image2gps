"""v8 checks (results -> report_materials/results/eval_v8.txt):
  1. GPU: v7 (database up to 11-30) on the 279 photos of 12-01 (another day)       [patched GPU copy, as eval_v7_gpu.py]
  2. GPU: v8 on the 10 course samples
  3. CPU (as the leaderboard): v7 vs v8, same 30 photos (10 samples x 3), 2 batches -> time ratio
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe eval_v8.py <scratch_dir>
"""
import importlib.util, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import eval_v7_gpu as G   # noqa: E402  (scratch dir = argv[1])

OUT = ROOT / "report_materials" / "results" / "eval_v8.txt"; LOG = []


def log(s):
    print(s, flush=True); LOG.append(s); OUT.write_text("\n".join(LOG) + "\n", encoding="utf-8")


def main():
    db3 = pd.read_csv(ROOT / "dataset_all3" / "train.csv"); n2 = len(pd.read_csv(ROOT / "dataset_all2" / "train.csv"))
    new = db3.iloc[n2:].reset_index(drop=True)
    paths = [ROOT / "dataset_all3" / f for f in new.file_name]; truth = new[["Latitude", "Longitude"]].values
    m7 = G.gpu_model(ROOT / "submission_v7", "v7g")
    e, t = G.run(m7, paths, truth)
    log(f"1. v7 (database 1277, up to 11-30) on {len(paths)} photos of 12-01: {G.stats(e)}  [{t:.0f} s]")
    pd.DataFrame({"file_name": new.file_name, "err_v7_m": e.round(2)}).to_csv(
        ROOT / "report_materials" / "results" / "eval_v8_newphotos_v7.csv", index=False)
    sa_dir = ROOT / "5190 final template" / "train"; sa = pd.read_csv(sa_dir / "metadata.csv")
    sp, st = [sa_dir / f for f in sa.file_name], sa[["Latitude", "Longitude"]].values
    e8, _ = G.run(G.gpu_model(ROOT / "submission_v8", "v8g"), sp, st); e7, _ = G.run(m7, sp, st)
    log(f"2. 10 course samples: v8 {e8.mean():.2f} m, v7 {e7.mean():.2f} m")
    del m7
    import torch
    torch.cuda.empty_cache()
    P = sp * 3; T = {}
    for d in ("submission_v7", "submission_v8"):
        spec = importlib.util.spec_from_file_location(d + "cpu", ROOT / d / "model.py")
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        M = mod.Model(ROOT / d / "model.pt").eval(); t0 = time.time(); M.predict(P[:16]); M.predict(P[16:]); T[d] = time.time() - t0
    r = T["submission_v8"] / T["submission_v7"]
    log(f"3. CPU, 30 photos: v7 {T['submission_v7']:.1f} s, v8 {T['submission_v8']:.1f} s (x{r:.2f}); "
        f"v7 on the leaderboard 248.6 s -> v8 about {248.6 * r:.0f} s (limit 420 s)")


if __name__ == "__main__":
    main()
