"""Read-only check: run the packaged submission model on the course's 10 sample images.

Prints, per image: predicted lat/lon, haversine error (m), top-3 regions with probabilities.
Also saves the same text to check_samples_out.txt (next to this script).
Nothing in submission/ or the dataset is modified.

Usage (from the project root, venv active):
    python v1\check_samples.py
"""
import argparse, importlib.util, math, sys
from pathlib import Path

import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

ap = argparse.ArgumentParser()
ap.add_argument("--sub", default=str(ROOT / "submission"))
ap.add_argument("--data", default=str(ROOT / "5190 final template" / "train"))
args = ap.parse_args()
sub, data = Path(args.sub), Path(args.data)

spec = importlib.util.spec_from_file_location("sub_model", sub / "model.py")
mod = importlib.util.module_from_spec(spec)
sys.modules["sub_model"] = mod
spec.loader.exec_module(mod)
m = mod.Model(sub / "model.pt").eval()

df = pd.read_csv(data / "metadata.csv")
R = 6371000.0


def hav(a, b, c, d):
    p1, p2 = math.radians(a), math.radians(c)
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(d - b) / 2) ** 2
    return 2 * R * math.asin(math.sqrt(h))


lines, errs = [], []
for _, r in df.iterrows():
    x = m._prepare(data / r["file_name"]).unsqueeze(0).float()
    with torch.no_grad():
        pos, logits = m.model(x)
    lat, lon = m.to_latlon(pos)[0].tolist()
    p = logits.softmax(-1)[0]
    top = p.topk(3)
    e = hav(r["Latitude"], r["Longitude"], lat, lon)
    errs.append(e)
    tops = ", ".join(f"R{i}:{v:.2f}" for v, i in zip(top.values.tolist(), top.indices.tolist()))
    lines.append(f"{r['file_name']:14s} err={e:6.1f} m  pred=({lat:.6f},{lon:.6f})  top3: {tops}")

lines.append(f"\nmean error over {len(errs)} images: {sum(errs)/len(errs):.2f} m")
out = "\n".join(lines)
print(out)
(HERE / "check_samples_out.txt").write_text(out + "\n", encoding="utf-8")
