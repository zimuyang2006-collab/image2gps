"""Time a submission folder on CPU with a limited number of threads (to imitate a small grading machine).
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe time_submission.py <submission folder> <threads>
Prints per-batch time, total predict time and the mean error on the 10 course samples.
"""
import importlib.util, math, sys, time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
SAMP = ROOT / "5190 final template" / "train" / "metadata.csv"


def main():
    sub, th = Path(sys.argv[1]), int(sys.argv[2])
    sp = importlib.util.spec_from_file_location("m", sub / "model.py"); m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    sp2 = importlib.util.spec_from_file_location("p", sub / "preprocess.py"); p = importlib.util.module_from_spec(sp2)
    sp2.loader.exec_module(p)
    model = m.Model(sub / "model.pt"); model.eval()
    torch.set_num_threads(th); cv2.setNumThreads(th)
    t0 = time.perf_counter(); X, y = p.prepare_data(str(SAMP)); tp = time.perf_counter() - t0
    t0 = time.perf_counter(); preds = model.predict(list(X)); tm = time.perf_counter() - t0
    y = np.asarray(y, dtype=float); P = np.asarray(preds, dtype=float)
    lat = np.radians(y[:, 0]); dlat = np.radians(P[:, 0] - y[:, 0]); dlon = np.radians(P[:, 1] - y[:, 1])
    a = np.sin(dlat / 2) ** 2 + np.cos(lat) * np.cos(np.radians(P[:, 0])) * np.sin(dlon / 2) ** 2
    err = 2 * 6371000.0 * np.arcsin(np.sqrt(a))
    print(f"{sub.name}, {th} threads: preprocess {tp:.1f} s, predict {tm:.1f} s for {len(y)} photos, "
          f"mean error {err.mean():.3f} m")


if __name__ == "__main__":
    main()
