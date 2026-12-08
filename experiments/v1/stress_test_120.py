"""Load test of a submission like the leaderboard run: 120 photos (10 course samples + 24 gated synthetic pasted-object
photos from report_materials/results/synthetic_queries + 86 normal own photos), predict() in batches of 32 as
eval_project_a.py does, torch/cv2 limited to <threads>. Reports time per batch, total, and peak memory (Windows).
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe stress_test_120.py <submission folder> <threads>
"""
import ctypes, ctypes.wintypes, importlib.util, sys, time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
SAMP = ROOT / "5190 final template" / "train"; SYN = ROOT / "report_materials" / "results" / "synthetic_queries"
DB = ROOT / "dataset_all" / "train.csv"


class PMC(ctypes.Structure):
    _fields_ = [("cb", ctypes.wintypes.DWORD), ("PageFaultCount", ctypes.wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]


def mem_gb():
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
    k32.K32GetProcessMemoryInfo.argtypes = [ctypes.wintypes.HANDLE, ctypes.POINTER(PMC), ctypes.wintypes.DWORD]
    c = PMC(); c.cb = ctypes.sizeof(PMC)
    k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return c.WorkingSetSize / 2**30, c.PeakWorkingSetSize / 2**30


def main():
    sub, th = Path(sys.argv[1]), int(sys.argv[2])
    db = pd.read_csv(DB); sa = pd.read_csv(SAMP / "metadata.csv")
    rows = [(str((SAMP / f).resolve()), la, lo) for f, la, lo in zip(sa.file_name, sa.Latitude, sa.Longitude)]
    idx = pd.read_csv(SYN / "index.csv"); g = idx[idx.gated].head(24)
    pos = {f: (la, lo) for f, la, lo in zip(db.file_name, db.Latitude, db.Longitude)}
    rows += [(str(SYN / r.file), *pos[r.own_photo]) for r in g.itertuples()]
    rest = db[~db.file_name.isin(idx.own_photo)].sample(86, random_state=0)
    rows += [(str((DB.parent / f).resolve()), la, lo) for f, la, lo in zip(rest.file_name, rest.Latitude, rest.Longitude)]
    csv = HERE / "_stress120.csv"
    pd.DataFrame(rows, columns=["file_name", "Latitude", "Longitude"]).to_csv(csv, index=False)

    sp = importlib.util.spec_from_file_location("m", sub / "model.py"); m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    sp2 = importlib.util.spec_from_file_location("p", sub / "preprocess.py"); p = importlib.util.module_from_spec(sp2)
    sp2.loader.exec_module(p)
    t0 = time.perf_counter(); model = m.Model(sub / "model.pt"); model.eval(); tl = time.perf_counter() - t0
    torch.set_num_threads(th); cv2.setNumThreads(th)
    t0 = time.perf_counter(); X, y = p.prepare_data(str(csv)); tp = time.perf_counter() - t0
    X = list(X); total = 0.0
    print(f"{sub.name}: load {tl:.1f} s, preprocess {tp:.1f} s for {len(X)} photos, memory {mem_gb()[0]:.2f} GB", flush=True)
    for i in range(0, len(X), 32):
        t0 = time.perf_counter(); model.predict(X[i:i + 32]); dt = time.perf_counter() - t0; total += dt
        print(f"  batch {i // 32 + 1}: {dt:6.1f} s   memory now {mem_gb()[0]:.2f} GB, peak {mem_gb()[1]:.2f} GB", flush=True)
    print(f"TOTAL predict {total:.1f} s ({total / 60:.1f} min) with {th} threads; peak memory {mem_gb()[1]:.2f} GB")
    csv.unlink()


if __name__ == "__main__":
    main()
