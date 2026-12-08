"""Report / slide figures in one paper style: every figure is drawn at its print size (full width 7.0 in, column 3.4 in)
with ONE font (Arial, 8 pt) for all text, black text only, and no transparency. All numbers are read from, or copied
verbatim from, files in report_materials/results/ (named next to each figure).
Writes PDF (report) + PNG 300 dpi (slides; build_slides.ps1 places them at a common scale) to report/figures/.
Needs the basemaps from report_maps.py.   Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe report_figures_v2.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402
from matplotlib.lines import Line2D                   # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle  # noqa: E402
from PIL import Image, ImageOps                       # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIG, RES = ROOT / "report" / "figures", ROOT / "report_materials" / "results"
FS = 8                                                # the only font size used in any figure
plt.rcParams.update({
    "font.family": "Arial", "font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS, "axes.titleweight": "normal",
    "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS, "legend.frameon": False,
    "text.color": "black", "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black",
    "axes.edgecolor": "black", "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 3, "ytick.major.size": 3, "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": "#d9d9d9", "grid.linewidth": 0.5, "pdf.fonttype": 42, "ps.fonttype": 42})
FULL, COL = 6.875, 3.25                              # print widths (in): text width, column width
BLUE, LBLUE2, ORANGE, GREEN, RED, GREY = "#3b6fb6", "#9fbbe3", "#e08a1e", "#2a9d5c", "#d62728", "#8c8c8c"
LBLUE, LORANGE, LGREY = "#dbe6f5", "#fbe5c8", "#ececec"
K = "black"


def save(fig, name):
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02, **kw)
    plt.close(fig)
    print("written", name)


def photo(name, size=None):
    im = ImageOps.exif_transpose(Image.open(ROOT / "dataset" / "images" / name)).convert("RGB")
    if size:
        im.thumbnail(size, Image.LANCZOS)
    return np.asarray(im)


def label_bars(ax, rects, fmt="{:.1f}", dy=0.25):
    for r in rects:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + dy, fmt.format(r.get_height()), ha="center", va="bottom")


# ---------------------------------------------------------------- 1. shooting protocol (one station, 8 shots)
def fig_protocol():
    fig, axs = plt.subplots(3, 3, figsize=(COL, 4.25), gridspec_kw=dict(wspace=0.03, hspace=0.03, left=0, right=1, bottom=0, top=1))
    m = np.asarray(Image.open(FIG / "src" / "map_station.png").convert("RGB"))
    c = m.shape[0] // 2; rw, rh = 180, 240                       # 3:4 crop around the station (map centre)
    ax = axs[1, 1]; ax.imshow(m[c - rh:c + rh, c - rw:c + rw]); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(K); s.set_linewidth(0.6)
    cx, cy = rw, rh
    for k in range(8):                                            # schematic viewing directions, clockwise
        ang = np.pi / 2 - k * np.pi / 4
        ax.add_patch(FancyArrowPatch((cx + 28 * np.cos(ang), cy - 28 * np.sin(ang)), (cx + 118 * np.cos(ang), cy - 118 * np.sin(ang)),
                                     arrowstyle="-|>", mutation_scale=7, color=RED, lw=1.0))
        ax.text(cx + 146 * np.cos(ang), cy - 146 * np.sin(ang), str(k + 1), ha="center", va="center", color=K)
    slot = [(0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0), (0, 0)]   # shot k -> grid cell, clockwise from top
    for k, (r_, c_) in enumerate(slot):
        a = axs[r_, c_]; a.imshow(photo(f"IMG_{2913 + k}.jpg", (300, 400))); a.set_axis_off()
        a.text(0.06, 0.94, str(k + 1), transform=a.transAxes, va="top", ha="left", color=K,
               bbox=dict(boxstyle="square,pad=0.25", fc="white", ec=K, lw=0.6))
    save(fig, "fig_protocol")


# ---------------------------------------------------------------- 2. coverage (report version: map + legend)
def fig_coverage():
    ph = pd.read_csv(ROOT / "dataset_all3" / "photos.csv")
    n = ph.new.value_counts()
    m = np.asarray(Image.open(FIG / "src" / "map_coverage.png").convert("RGB"))
    fig = plt.figure(figsize=(FULL, 4.6))
    ax = fig.add_axes([0, 0, 0.62, 1]); ax.imshow(m); ax.set_axis_off()
    h = [Line2D([], [], ls="", marker="o", ms=5, mfc=BLUE, mec="white", label=f"Nov 21–24: {n[0]:,} photos"),
         Line2D([], [], ls="", marker="o", ms=5, mfc=ORANGE, mec="white", label=f"Nov 30: {n[1]:,} photos"),
         Line2D([], [], ls="", marker="o", ms=5, mfc=GREEN, mec="white", label=f"Dec 1: {n[2]:,} photos"),
         Line2D([], [], ls="", marker="o", ms=7, mfc="none", mec=RED, mew=1.3, label="removed for GPS drift: 28"),
         Line2D([], [], ls="", marker="o", ms=9, mfc="none", mec=K, mew=1.5, label="example station (Fig. 1)"),
         Line2D([], [], ls="--", color=K, lw=1.2, label="test region (course handout)")]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.64, 0.80), labelspacing=1.0, handlelength=2.0)
    fig.text(0.64, 0.30, f"{len(ph):,} collected, {len(ph) - 28:,} used\npositions: raw phone GPS", va="top", linespacing=1.6)
    save(fig, "fig_coverage")


# ---------------------------------------------------------------- 3. pipeline diagram
def box(ax, x, y, w, h, text, fc, ls="-", bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc=fc, ec=K, lw=0.7, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, p, q, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, color=K, lw=0.7, ls=ls, shrinkA=0, shrinkB=0))


def fig_pipeline():
    W, H = 140, 50
    fig, ax = plt.subplots(figsize=(FULL, FULL * H / W)); fig.subplots_adjust(0, 0, 1, 1); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_axis_off()
    ax.imshow(photo("IMG_2915.jpg", (300, 400)), extent=(0, 11.5, 18, 33.3), aspect="auto", zorder=1)
    ax.text(5.75, 16.8, "query\n224×224", ha="center", va="top", linespacing=1.2)
    rows = [(40, "ConvNeXt-Tiny\nfine-tuned (ours)", LBLUE, "drop unseen cells\n→ 768-d", LORANGE),
            (26, "DINOv2 ViT-B\n+ SALAD head", LGREY, "→ 8448-d", "white"),
            (12, "DINOv2 ViT-S\npatch tokens", LGREY, "VLAD, 64 words\n→ PCA 256-d", LORANGE)]
    for y, t1, c1, t2, c2 in rows:
        box(ax, 15, y - 4, 25, 8, t1, c1); box(ax, 44, y - 4, 24, 8, t2, c2)
        arrow(ax, (11.8, 25.6), (14.8, y)); arrow(ax, (40.2, y), (43.8, y)); arrow(ax, (68.2, y), (72.8, 26 + (y - 26) * 0.3))
    box(ax, 72.5, 19, 20.5, 14, "cosine to 1,528\nown photos,\nz-score, sum", "white")
    box(ax, 96.5, 19, 18, 14, "LoFTR\n+ RANSAC\non top-K", LGREY)
    box(ax, 118, 19, 22, 14, "inlier-weighted\nmean position\n→ (lat, lon)", "white")
    arrow(ax, (93.2, 26), (96.3, 26)); arrow(ax, (114.7, 26), (117.8, 26))
    box(ax, 72.5, 40.5, 42, 8.5, "gate: ≥ 12 of 49 locations unseen\n→ K = 30, else K = 7", "white", ls="--")
    ax.plot([27.5, 27.5, 72.1], [44.2, 44.75, 44.75], ls="--", color=K, lw=0.7)
    arrow(ax, (71.6, 44.75), (72.3, 44.75)); arrow(ax, (105.5, 40.3), (105.5, 33.2), ls="--")
    ax.plot([82.75, 82.75, 129], [18.8, 13.5, 13.5], ls="--", color=K, lw=0.7); arrow(ax, (129, 13.5), (129, 18.8), ls="--")
    ax.text(106, 12.2, "fallback if nothing is verified: softmax over top-3", ha="center", va="top")
    for i, (fc, lab) in enumerate(((LBLUE, "trained by us"), (LGREY, "pretrained, frozen"),
                                   (LORANGE, "fitted on our photos"))):
        x0 = 15 + i * 32
        ax.add_patch(Rectangle((x0, 1.2), 3.2, 2.6, fc=fc, ec=K, lw=0.6)); ax.text(x0 + 4.4, 2.5, lab, va="center")
    save(fig, "fig_pipeline")


# ---------------------------------------------------------------- 4. leaderboard progression
LB = [("course baseline", 63.41, "base"), ("classification", 36.47, "method"), ("hierarchy (reverted)", 39.46, "fail"),
      ("+241 photos", 28.58, "data"), ("retrieval, cell filter", 25.72, "method"), ("+DINOv2, +LoFTR", 19.34, "method"),
      ("+patch VLAD", 17.96, "method"), ("+SALAD, int8", 12.54, "method"), ("VLAD score, LoFTR 320", 12.15, "method"),
      ("many changes (reverted)", 14.38, "fail"), ("224-only rule", 12.68, "rule"), ("+197 photos", 11.48, "data"),
      ("+279 photos", 11.36, "data"), ("−28 drifted (final)", 11.35, "data")]
KCOL = {"base": GREY, "method": BLUE, "data": ORANGE, "rule": "#404040", "fail": "white"}


def fig_lb():
    fig, ax = plt.subplots(layout="constrained", figsize=(FULL, 2.75))
    xs = np.arange(len(LB)); ys = np.array([v for _, v, _ in LB])
    ok = [i for i, (_, _, k) in enumerate(LB) if k != "fail"]
    ax.plot(xs[ok], ys[ok], color=GREY, lw=0.8, zorder=1)
    last = None
    for i, (name, v, k) in enumerate(LB):
        ax.scatter(i, v, s=26, zorder=3, facecolor=KCOL[k], edgecolor=K if k == "fail" else KCOL[k], lw=0.8)
        ax.annotate(f"{v:.2f}", (i, v), textcoords="offset points", xytext=(0, 5), ha="center", va="bottom")
        if k == "fail":
            continue
        if k == "data" and last is not None:
            ax.annotate(f"({v - last:+.2f})".replace("-", "−"), (i, v), textcoords="offset points", xytext=(0, -6), ha="center", va="top")
        last = v
    ax.set_xticks(xs); ax.set_xticklabels([n for n, _, _ in LB], rotation=30, ha="right", rotation_mode="anchor")
    ax.set_ylabel("leaderboard mean error (m)"); ax.set_ylim(0, 72); ax.set_xlim(-0.6, len(LB) - 0.4)
    ax.grid(axis="y"); ax.set_axisbelow(True)
    h = [Line2D([], [], ls="", marker="o", ms=5, mfc=KCOL[k], mec=K if k == "fail" else KCOL[k], mew=0.8, label=lab)
         for k, lab in (("method", "method change"), ("data", "more or cleaner photos, same method"),
                        ("rule", "course rule (224×224 inputs)"), ("fail", "regressed, reverted"))]
    ax.legend(handles=h, loc="upper right")
    save(fig, "fig_lb_progress")


# ---------------------------------------------------------------- 5. holdout build-up (one component at a time)
# sparse / dense mean error (m) on the 96-photo holdout; sources in report_materials/results:
#   holdout_ablation_out.txt (rows cnx A-only, cnx full, cnx+cls448, cnx+cls+vlad448, cnx+cls+vlad322),
#   holdout_salad_out.txt (cnx + vlad + salad sq), holdout_v6_sweep_out.txt (320 K7 m20), robustness_holdout.txt (clean, C)
BUILD = [("ConvNeXt\nretrieval", 19.36, 14.28), ("+ LoFTR\nverification", 17.87, 11.97),
         ("+ DINOv2\nglobal", 13.64, 11.36), ("+ DINOv2\npatch VLAD", 12.81, 10.07), ("DINOv2\nat 322 px", 12.07, 9.21),
         ("+ SALAD\n(replaces CLS)", 11.67, 7.81), ("LoFTR 320 px\n(v6)", 11.15, 6.63), ("224-only\n+ gate (final)", 10.67, None)]


def fig_buildup():
    fig, ax = plt.subplots(layout="constrained", figsize=(FULL, 2.6))
    x = np.arange(len(BUILD)); w = 0.38
    sp = [b[1] for b in BUILD]; de = [b[2] for b in BUILD]
    b1 = ax.bar(x - w / 2, sp, w, color=BLUE, label="sparse: no photo of the query's station in the database")
    b2 = ax.bar([i + w / 2 for i, d in enumerate(de) if d], [d for d in de if d], w, color=LBLUE2,
                label="dense: other photos of the same station in the database")
    label_bars(ax, b1); label_bars(ax, b2)
    ax.axhline(6.5, color=RED, ls="--", lw=0.8, label="sparse oracle: always the nearest database photo (6.5 m)")
    ax.set_xticks(x); ax.set_xticklabels([b[0] for b in BUILD])
    ax.set_ylabel("holdout mean error (m)"); ax.set_ylim(0, 22); ax.legend(loc="upper right")
    ax.grid(axis="y"); ax.set_axisbelow(True)
    save(fig, "fig_holdout_buildup")


# ---------------------------------------------------------------- 6. baselines vs ours (holdout, sparse)  basic_knn_out.txt
def fig_baselines():
    rows = [("ResNet-18 (ImageNet), 1-NN", 39.52, GREY), ("ConvNeXt-T (ImageNet), 1-NN", 32.22, GREY),
            ("DINOv2-S, 1-NN", 23.69, GREY), ("our pipeline (final)", 10.67, BLUE)]
    fig, ax = plt.subplots(layout="constrained", figsize=(COL, 1.75))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=0.6)
    for yi, r in zip(y, rows):
        ax.text(r[1] + 0.8, yi, f"{r[1]:.1f}", va="center")
    ax.axvline(6.5, color=RED, ls="--", lw=0.8); ax.text(7.2, len(rows) - 0.55, "oracle 6.5", va="center")
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows]); ax.set_xlabel("holdout mean error (m), sparse")
    ax.set_xlim(0, 45); ax.set_ylim(-0.6, len(rows) - 0.2)
    save(fig, "fig_baselines")


# ---------------------------------------------------------------- 7. robustness   robustness_holdout.txt
def fig_robustness():
    rows = []
    for line in (RES / "robustness_holdout.txt").read_text(encoding="utf-8").splitlines()[2:]:
        if "mean" not in line:
            continue
        name = line.split("mean")[0].strip(); mean = float(line.split("mean")[1].split("m")[0])
        rows.append((name, mean))
    clean = dict(rows)["clean"]
    rows = sorted([r for r in rows if r[0] != "clean"], key=lambda r: r[1])
    nice = {"rot90 (sideways)": "rotated 90° (sideways)", "tilt 10 deg": "tilted 10°", "crop 70% (zoom)": "centre crop 70%",
            "landscape 4:3 band": "landscape 4:3 band", "dark x0.4": "darker ×0.4", "bright x1.6": "brighter ×1.6",
            "blur r3": "Gaussian blur r = 3", "grayscale": "grayscale", "jpeg q15": "JPEG quality 15", "mirror": "mirrored",
            "low-res 128": "low-res (128 px)"}
    fig, ax = plt.subplots(layout="constrained", figsize=(COL, 2.45))
    y = np.arange(len(rows)); d = [r[1] - clean for r in rows]
    ax.barh(y, d, color=GREY, height=0.62)
    for yi, v in zip(y, d):
        ax.text(max(v, 0) + 0.15, yi, f"+{v:.2f}", va="center")
    ax.set_yticks(y); ax.set_yticklabels([nice.get(r[0], r[0]) for r in rows])
    ax.set_xlabel(f"increase in mean error (m) over clean ({clean:.2f} m)"); ax.set_xlim(0, 10)
    save(fig, "fig_robustness")


# ---------------------------------------------------------------- 8. GPS drift check   check_new_labels.csv
def fig_drift():
    c = pd.read_csv(RES / "check_new_labels.csv")
    fig, ax = plt.subplots(layout="constrained", figsize=(COL, 2.45))
    keep = ~c["drop"].astype(bool); sus = c.suspect.astype(bool)
    ax.scatter(c.best_inliers[keep & ~sus], c.pred_diff_m[keep & ~sus], s=6, color=GREEN, lw=0,
               label=f"kept ({int((keep & ~sus).sum())})")
    ax.scatter(c.best_inliers[keep & sus], c.pred_diff_m[keep & sus], s=12, facecolor="white", edgecolor=ORANGE, lw=0.8,
               label=f"suspect, group kept ({int((keep & sus).sum())})")
    ax.scatter(c.best_inliers[~keep], c.pred_diff_m[~keep], s=14, marker="x", color=RED, lw=0.9,
               label=f"removed ({int((~keep).sum())})")
    ax.axvline(50, color=K, ls="--", lw=0.6); ax.axhline(10, color=K, ls="--", lw=0.6)
    ax.text(590, 125, "upper right: same scene as an\nearlier photo, label > 10 m off", ha="right", va="top")
    ax.set_xlabel("best LoFTR inliers against Nov 21–30 photos"); ax.set_ylabel("|Dec 1 label − v7 prediction| (m)")
    ax.set_xlim(-5, 600); ax.set_ylim(0, 130); ax.legend(loc="center right", handletextpad=0.2)
    save(fig, "fig_gps_drift")


# ---------------------------------------------------------------- 9. which retrieval branches (holdout_ablation_out.txt, 448 rows)
def fig_branches():
    rows = [("ConvNeXt", 17.87, 11.97), ("DINOv2 CLS", 16.00, 14.02), ("VLAD", 13.81, 9.62), ("ConvNeXt\n+ CLS", 13.64, 11.36),
            ("CLS\n+ VLAD", 12.94, 11.18), ("ConvNeXt\n+ VLAD", 12.99, 9.58), ("all three", 12.81, 10.07)]
    fig, ax = plt.subplots(layout="constrained", figsize=(5.6, 2.4))
    x = np.arange(len(rows)); w = 0.38
    b1 = ax.bar(x - w / 2, [r[1] for r in rows], w, color=BLUE, label="sparse")
    b2 = ax.bar(x + w / 2, [r[2] for r in rows], w, color=LBLUE2, label="dense")
    label_bars(ax, b1); label_bars(ax, b2)
    ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows]); ax.set_ylabel("holdout mean error (m)")
    ax.set_ylim(0, 20); ax.legend(loc="upper right"); ax.grid(axis="y"); ax.set_axisbelow(True)
    save(fig, "fig_branches")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    for f in (fig_protocol, fig_coverage, fig_pipeline, fig_lb, fig_buildup, fig_baselines, fig_robustness, fig_drift,
              fig_branches):
        f()
