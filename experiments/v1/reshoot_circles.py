"""Re-shooting map, simple version: ONLY the big red circles (40 m around the course samples, merged into areas).
Outputs: report_materials/results/reshoot_map_circles.png, report_materials/results/reshoot_circles.csv
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe reshoot_circles.py
"""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; OUT = ROOT / "report_materials" / "results"
R, RAD, MERGE = 6371000.0, 40.0, 20.0


def main():
    sa = pd.read_csv(ROOT / "5190 final template" / "train" / "metadata.csv")
    lat0, lon0 = sa.Latitude.mean(), sa.Longitude.mean(); c0 = math.cos(math.radians(lat0))
    Q = np.stack([R * np.radians(sa.Longitude - lon0) * c0, R * np.radians(sa.Latitude - lat0)], -1)
    # merge samples closer than MERGE m into one area (single linkage)
    lab = list(range(len(Q)))
    for i in range(len(Q)):
        for j in range(len(Q)):
            if np.linalg.norm(Q[i] - Q[j]) <= MERGE:
                a, b = lab[i], lab[j]; lab = [a if l == b else l for l in lab]
    areas = []
    for k, l in enumerate(sorted(set(lab), key=lambda l: -lab.count(l))):
        P = Q[np.array(lab) == l]; c = P.mean(0)
        areas.append(dict(area="ABCDEFG"[k], n_samples=len(P), center=c,
                          latitude=round(lat0 + math.degrees(c[1] / R), 6),
                          longitude=round(lon0 + math.degrees(c[0] / (R * c0)), 6),
                          radius_m=round(RAD + max(np.linalg.norm(P - c, axis=1)))))
    pd.DataFrame([{k: v for k, v in a.items() if k != "center"} for a in areas]).assign(
        shoot="walk every path inside the circle; stop every ~5 m; 8 photos per stop (turn ~45 deg each)"
    ).to_csv(OUT / "reshoot_circles.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 9), dpi=110)
    for a in areas:
        c = a["center"]
        ax.add_patch(plt.Circle(c, a["radius_m"], color="#d62728", alpha=0.12))
        ax.add_patch(plt.Circle(c, a["radius_m"], color="#d62728", fill=False, lw=3))
        ax.text(c[0], c[1], a["area"], ha="center", va="center", fontsize=26, weight="bold", color="#7f0000")
        side = 1 if a["area"] != "A" else -1               # label outside the circle
        ax.text(c[0] + side * (a["radius_m"] + 4), c[1],
                f"{a['area']}: {a['latitude']}, {a['longitude']}\nradius {a['radius_m']} m",
                ha="left" if side > 0 else "right", va="center", fontsize=11, weight="bold", color="#7f0000")
    C = np.array([a["center"] for a in areas]); mid = (C.min(0) + C.max(0)) / 2
    ext = max(np.abs(a["center"] - mid).max() + a["radius_m"] for a in areas) + 15
    x0, y0, x1, y1 = mid[0] - ext - 70, mid[1] - ext, mid[0] + ext + 70, mid[1] + ext
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal")
    ax.plot([x0 + 8, x0 + 28], [y0 + 8, y0 + 8], color="black", lw=3)
    ax.text(x0 + 18, y0 + 10, "20 m", ha="center", fontsize=10)
    ax.annotate("N", xy=(x1 - 10, y1 - 6), xytext=(x1 - 10, y1 - 24), ha="center", fontsize=14, weight="bold",
                arrowprops=dict(arrowstyle="-|>", lw=2, color="black"))
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("Re-shooting areas (shoot densely inside the red circles)", fontsize=13)
    fig.tight_layout(); fig.savefig(OUT / "reshoot_map_circles.png"); plt.close(fig)
    for a in areas:
        print(a["area"], a["n_samples"], a["latitude"], a["longitude"], a["radius_m"])


if __name__ == "__main__":
    main()
