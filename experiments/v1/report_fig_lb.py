"""Report figure: leaderboard error of every uploaded version, coloured by what changed (data vs. method vs. rule).
Output: report/figures/lb_progress.pdf and .png.   Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe report_fig_lb.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "report" / "figures"
# (label, leaderboard mean error m, kind of change)
LB = [("course\nbaseline", 63.41, "base"), ("D: ConvNeXt\n40-region cls", 36.47, "method"),
      ("v2: 4-layer\nmodel", 39.46, "method"), ("D_all: +241\nphotos", 28.58, "data"),
      ("knn_mask:\nretrieval", 25.72, "method"), ("dino_v2: +DINOv2\n+LoFTR", 19.34, "method"),
      ("dino_v3:\n+VLAD", 17.96, "method"), ("v5c: +SALAD\nint8", 12.54, "method"),
      ("v6: +patch\nVLAD, 320", 12.15, "method"), ("C: 224x224\nonly", 12.68, "rule"),
      ("v7: +197\nphotos", 11.48, "data")]
COL = {"base": "#9e9e9e", "method": "#4a78c8", "data": "#d9822b", "rule": "#7f7f7f"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 3.6), dpi=150)
    x = range(len(LB))
    ax.plot(x, [v for _, v, _ in LB], color="#bbbbbb", lw=1, zorder=1)
    for i, (lab, v, k) in enumerate(LB):
        ax.scatter(i, v, s=60, color=COL[k], zorder=3)
        ax.annotate(f"{v:.2f}", (i, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    ax.set_xticks(list(x)); ax.set_xticklabels([lab for lab, _, _ in LB], fontsize=7)
    ax.set_ylabel("leaderboard mean error (m)"); ax.set_ylim(0, 70); ax.grid(axis="y", alpha=0.3)
    for k, name in (("method", "method change"), ("data", "more own photos (same method)"), ("rule", "224x224-only inputs")):
        ax.scatter([], [], color=COL[k], label=name)
    ax.legend(fontsize=8, loc="upper right", frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"lb_progress.{ext}")
    print("written", OUT / "lb_progress.pdf")


if __name__ == "__main__":
    main()
