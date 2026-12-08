"""Compare two submissions' predictions on the same 120 photos (as stress_test_120.py: 10 samples + 24 gated synthetic
+ 86 own photos): distance between their answers, and each one's error against the labels. CPU, 8 threads.
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe compare_submissions.py <submission A> <submission B>
"""
import importlib.util, math, sys, time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
SAMP = ROOT / "5190 final template" / "train"; SYN = ROOT / "report_materials" / "results" / "synthetic_queries"
DB = ROOT / "dataset_all" / "train.csv"


def load(sub, name):
    sp = importlib.util.spec_from_file_location(name, sub / "model.py"); m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    sp2 = importlib.util.spec_from_file_location(name + "_p", sub / "preprocess.py"); p = importlib.util.module_from_spec(sp2)
    sp2.loader.exec_module(p)
    return m.Model(sub / "model.pt"), p


def main():
    a, b = Path(sys.argv[1]), Path(sys.argv[2])
    db = pd.read_csv(DB); sa = pd.read_csv(SAMP / "metadata.csv")
    rows = [(str((SAMP / f).resolve()), la, lo) for f, la, lo in zip(sa.file_name, sa.Latitude, sa.Longitude)]
    idx = pd.read_csv(SYN / "index.csv"); g = idx[idx.gated].head(24)
    pos = {f: (la, lo) for f, la, lo in zip(db.file_name, db.Latitude, db.Longitude)}
    rows += [(str(SYN / r.file), *pos[r.own_photo]) for r in g.itertuples()]
    rest = db[~db.file_name.isin(idx.own_photo)].sample(86, random_state=0)
    rows += [(str((DB.parent / f).resolve()), la, lo) for f, la, lo in zip(rest.file_name, rest.Latitude, rest.Longitude)]
    csv = HERE / "_compare120.csv"; pd.DataFrame(rows, columns=["file_name", "Latitude", "Longitude"]).to_csv(csv, index=False)
    torch.set_num_threads(8); cv2.setNumThreads(8)
    preds, ys = {}, None
    for sub, nm in ((a, "A"), (b, "B")):
        model, pre = load(sub, nm); model.eval(); X, y = pre.prepare_data(str(csv)); X = list(X); ys = np.asarray(y)
        t0 = time.perf_counter(); out = []
        for i in range(0, len(X), 32):
            out += model.predict(X[i:i + 32])
        preds[nm] = np.asarray(out); print(f"{sub.name}: predict {time.perf_counter() - t0:.0f} s", flush=True)
    csv.unlink()

    def hav(p, q):
        la1, lo1, la2, lo2 = map(np.radians, (p[:, 0], p[:, 1], q[:, 0], q[:, 1]))
        h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
        return 2 * 6371000.0 * np.arcsin(np.sqrt(h))

    dAB = hav(preds["A"], preds["B"]); eA = hav(preds["A"], ys); eB = hav(preds["B"], ys)
    print(f"answers differ: median {np.median(dAB):.2f} m, p90 {np.percentile(dAB, 90):.2f} m, max {dAB.max():.1f} m, "
          f"identical (< 0.5 m) {(dAB < 0.5).mean():.0%}")
    for nm, e in (("A " + a.name, eA), ("B " + b.name, eB)):
        print(f"{nm}: mean error {e.mean():.2f} m (samples {e[:10].mean():.2f}, synthetic {e[10:34].mean():.2f}, own {e[34:].mean():.2f})")


if __name__ == "__main__":
    main()
