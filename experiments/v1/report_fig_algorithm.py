"""Step-by-step algorithm figures with the final submission (submission_v8b, CPU, same computation as Model.predict):
  report/figures/fig_alg_cells.{pdf,png}     : unseen-region detection (3x3 cell scores, 7x7 gate) for two course samples
  report/figures/fig_alg_retrieval.{pdf,png} : top-3 own photos of each retrieval branch and of the fused ranking
  report/figures/fig_alg_fusion.{pdf,png}    : raw cosine scores per branch, and the z-scored contributions of the top 8
  report/figures/fig_alg_verify.{pdf,png}    : LoFTR inliers of the shortlist and the inlier-weighted mean in metres
  report_materials/results/alg_walkthrough.csv / alg_walkthrough_out.txt : numbers behind the figures
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe report_fig_algorithm.py diag          (all 10 samples, print only)
                  ..\\.venv5190\\Scripts\\python.exe report_fig_algorithm.py [RETRIEVAL.jpg VERIFY.jpg GATED.jpg]
"""
import io, math, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402
import torch                      # noqa: E402
import torch.nn.functional as F   # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from PIL import Image, ImageOps   # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import report_figures_v2 as RF    # noqa: E402  (style, save(), colours)
import report_fig_examples as EX  # noqa: E402  (load(), match())

R_EARTH = 6371000.0
BR = [("ConvNeXt (unseen cells dropped)", RF.BLUE), ("SALAD", RF.GREY), ("patch VLAD", RF.ORANGE)]


@torch.no_grad()
def analyse(mod, M, img, true_xy, xydb, with_loftr=True):
    """Everything Model.predict computes for one photo, kept per step."""
    net = M.model; x = M._prepare(img)[None].float()
    f4 = net.backbone.features(x)
    # 3x3 cell scores (keep_cells) and 7x7 location scores (never_seen_fine)
    q = F.normalize(F.adaptive_avg_pool2d(f4, net.grid).flatten(2).transpose(1, 2).float(), dim=-1)
    s = torch.einsum("bpd,nqd->bpnq", q, net.db_cells.float()).masked_fill(~net.nb[None, :, None, :], float("-inf"))
    cell = s.amax(dim=(2, 3))[0].numpy()
    keep = net.keep_cells(f4)[0].numpy()
    r3 = torch.arange(7) * 3 // 7; cell_of = (r3[:, None] * 3 + r3[None, :]).flatten()
    loc = F.normalize(f4.flatten(2).transpose(1, 2).float(), dim=-1)
    sl = torch.einsum("bld,nqd->blnq", loc, net.db_cells.float()).masked_fill(~net.nb[cell_of][None, :, None, :],
                                                                               float("-inf"))
    locs = sl.amax(dim=(2, 3))[0].numpy().reshape(7, 7)
    unseen = int((locs < mod.FINE_FLOOR).sum())
    # three similarity vectors, z-scored and summed
    _, _, s_cnx = net(x)
    s_salad = F.normalize(net.salad(M._salad_x(img)[None].float()).float(), dim=1) @ net.db_salad.float().t()
    tok = net.dino.forward_features(M._dino_x(img)[None].float())["x_norm_patchtokens"][0]
    s_vlad = net.vlad_embed(tok)[None] @ net.db_vlad.float().t()
    raw = [s_cnx.float()[0].numpy(), s_salad[0].numpy(), s_vlad[0].numpy()]
    zs = [(r - r.mean()) / r.std(ddof=1) for r in raw]          # torch .std() is the unbiased one
    fused = zs[0] + zs[1] + zs[2]
    order = np.argsort(-fused)
    dist = np.linalg.norm(xydb - true_xy, axis=1)
    # fallback: softmax over the top FUSE_K fused scores
    t3 = order[:mod.FUSE_K]; w = np.exp((fused[t3] - fused[t3[0]]) / mod.FUSE_T); w /= w.sum()
    fb = (w[:, None] * xydb[t3]).sum(0)
    out = dict(cell=cell, keep=keep, locs=locs, unseen=unseen, raw=raw, zs=zs, fused=fused, order=order, dist=dist,
               fallback=fb, fb_w=w, gated=unseen >= mod.FINE_GATE_MIN)
    if not with_loftr:
        return out
    gated = out["gated"]
    K, L = (mod.SHORT_GATED, mod.LOFTR_LONG_GATED) if gated else (mod.SHORT_ALL, mod.LOFTR_LONG_ALL)
    m = mod.MIN_INL_GATED if gated else mod.MIN_INL_ALL
    ratio = 0.5 if gated else mod.SEL_RATIO_ALL
    cands = order[:K]; gq = M._grey(img, L)
    inl = np.array([int(EX.match(M, gq, M._db_grey(int(c), L))[2].sum()) for c in cands], float)
    best = inl.max(); thr = max(m, ratio * best)
    sel = inl >= thr if best >= m else np.zeros(len(inl), bool)
    pred = (inl[sel][:, None] * xydb[cands[sel]]).sum(0) / inl[sel].sum() if sel.any() else fb
    out.update(cands=cands, inl=inl, m=m, thr=thr, sel=sel, pred=pred, K=K)
    return out


def db_rgb(M, i):
    off = M.model.db_jpeg_off
    b = M.model.db_jpeg[int(off[i]):int(off[i + 1])].numpy().tobytes()
    return np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))


def q224(M, img):
    return np.asarray(M._pil224(img).resize((300, 400), Image.BICUBIC))   # un-squash to portrait 3:4 for display


def setup():
    mod, M = EX.load(); cfg = M.cfg
    sa = pd.read_csv(EX.SAMP / "metadata.csv")
    lat0, lon0 = cfg["origin"]
    xydb = M.model.db_xy.numpy().astype(np.float64) * cfg["scale_m"]

    def xy_of(lat, lon):
        return np.array([R_EARTH * math.radians(lon - lon0) * math.cos(math.radians(lat0)), R_EARTH * math.radians(lat - lat0)])
    return mod, M, sa, xydb, xy_of


def diag():
    mod, M, sa, xydb, xy_of = setup()
    for _, r in sa.iterrows():
        img = ImageOps.exif_transpose(Image.open(EX.SAMP / r.file_name)).convert("RGB")
        a = analyse(mod, M, img, xy_of(r.Latitude, r.Longitude), xydb)
        top1 = [a["dist"][np.argmax(z)] for z in a["raw"]]
        print(f"{r.file_name}: unseen {a['unseen']}/49 kept {int(a['keep'].sum())}/9 gated {a['gated']} | top1 dist "
              f"cnx {top1[0]:.1f} salad {top1[1]:.1f} vlad {top1[2]:.1f} fused {a['dist'][a['order'][0]]:.1f} | "
              f"inl {a['inl'].astype(int).tolist()} sel {int(a['sel'].sum())} | err {np.linalg.norm(a['pred'] - xy_of(r.Latitude, r.Longitude)):.1f} "
              f"fallback {np.linalg.norm(a['fallback'] - xy_of(r.Latitude, r.Longitude)):.1f}", flush=True)


# ---------------------------------------------------------------------------------------------------------------- figures
def fig_cells(M, mod, items):
    """items: list of (title, img, analysis)."""
    fig = plt.figure(figsize=(RF.FULL, 2.9))
    gs = fig.add_gridspec(1, 4, wspace=0.06, left=0, right=1, bottom=0, top=0.78)
    letters = "abcd"
    for k, (name, img, a) in enumerate(items):
        fig.text(0.5 * k + 0.003, 0.985, f"{name} ({'ordinary photo' if not a['gated'] else 'new trailer in view'})",
                 ha="left", va="top", fontweight="bold")
        q = q224(M, img); H, W = q.shape[:2]
        # 3x3 cells with their best similarity to any own-photo cell at the same or a neighbouring position
        ax = fig.add_subplot(gs[2 * k]); ax.imshow(q); ax.set_axis_off()
        for c in range(9):
            rr, cc = divmod(c, 3); x0, y0, w, h = cc * W / 3, rr * H / 3, W / 3, H / 3
            ax.add_patch(plt.Rectangle((x0, y0), w, h, fc="none", ec="white", lw=0.8))
            if not a["keep"][c]:
                ax.plot([x0 + 10, x0 + w - 10], [y0 + 10, y0 + h - 10], color=RF.RED, lw=1.0)
                ax.plot([x0 + 10, x0 + w - 10], [y0 + h - 10, y0 + 10], color=RF.RED, lw=1.0)
            ax.text(x0 + w / 2, y0 + h / 2, f"{a['cell'][c]:.2f}", ha="center", va="center",
                    bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
        ax.set_xlim(0, W); ax.set_ylim(H, 0)
        ax.set_title(f"({letters[2 * k]}) Step 1a, 3×3 cells:\n{int(9 - a['keep'].sum())} of 9 dropped (< {M.model.floor:.2f})",
                     loc="left")
        # 7x7 locations for the gate
        ax = fig.add_subplot(gs[2 * k + 1]); ax.imshow(q); ax.set_axis_off()
        for i in range(7):
            for j in range(7):
                x0, y0, w, h = j * W / 7, i * H / 7, W / 7, H / 7
                if a["locs"][i, j] < mod.FINE_FLOOR:
                    ax.add_patch(plt.Rectangle((x0 + 3, y0 + 3), w - 6, h - 6, fc="none", ec=RF.RED, lw=1.2))
                else:
                    ax.add_patch(plt.Rectangle((x0, y0), w, h, fc="none", ec="white", lw=0.4))
        ax.set_title(f"({letters[2 * k + 1]}) Step 2 gate, 7×7 locations:\n{a['unseen']} of 49 unseen (< {mod.FINE_FLOOR:.2f}) → "
                     f"{'top 30' if a['gated'] else 'top 7'}", loc="left")
    RF.save(fig, "fig_alg_cells")


def fig_grids(M, mod, img, a):
    """Schematic: where the 3x3 cells (Step 1a) and the 7x7 locations (Step 2 gate) come from."""
    fig = plt.figure(figsize=(RF.FULL, 2.25))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 137.5); ax.set_ylim(0, 42); ax.set_axis_off()
    K = "black"

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=K, lw=0.8, mutation_scale=8))

    def grid(x0, y0, s, n, lw=0.5, red=()):
        for i in range(n):
            for j in range(n):
                ax.add_patch(plt.Rectangle((x0 + j * s / n, y0 + s - (i + 1) * s / n), s / n, s / n, fc="white",
                                           ec=RF.RED if (i, j) in red else K, lw=1.1 if (i, j) in red else lw,
                                           zorder=3 if (i, j) in red else 2))
    # query photo
    q = q224(M, img); ax.imshow(q, extent=(0, 15, 10, 30), zorder=1)
    ax.text(0, 31.5, "query photo\n(resized to 224×224)", ha="left", va="bottom")
    arrow(16, 20, 20.5, 20)
    # ConvNeXt stages
    ax.text(23, 31.5, "ConvNeXt-Tiny, fine-tuned\non my photos (4 stages)", ha="left", va="bottom")
    xs, sizes = 23, [10, 8, 6, 4.5]
    for s, lab in zip(sizes, ["56×56\n×96", "28×28\n×192", "14×14\n×384", "7×7\n×768"]):
        ax.add_patch(plt.Rectangle((xs, 20 - s / 2), s, s, fc="#e6e6e6", ec=K, lw=0.6))
        ax.text(xs + s / 2, 20 - sizes[0] / 2 - 1.2, lab, ha="center", va="top")
        xs += s + 1.4
    arrow(xs - 0.6, 20, xs + 3.4, 20)
    # 7x7 feature map
    x7 = xs + 4; grid(x7, 13, 13, 7)
    ax.text(x7, 31.5, "7×7 feature map", ha="left", va="bottom")
    ax.text(x7, 11.8, "49 locations;\neach = one 768-d\nvector for ≈ 32×32\npx of the input", ha="left", va="top")
    # two branches
    xb = x7 + 21
    arrow(x7 + 13.5, 25, xb - 0.8, 34); arrow(x7 + 13.5, 15, xb - 0.8, 8)
    s = 11; grid(xb, 28.5, s, 3, lw=0.7)
    grid(xb, 1.5, s, 7, lw=0.35, red={(0, 0), (0, 1), (1, 5), (4, 3), (6, 0)})
    xt = xb + s + 2.5
    ax.text(xt, 39.5, "Step 1a (retrieval): 3×3 cells", ha="left", va="top", fontweight="bold")
    ax.text(xt, 36.0, f"Average the 7×7 map into 9 overlapping\ncells. Compare each cell with my photos'\n"
            f"cells at the same or a neighbouring spot;\nbest < {M.model.floor:.2f} → cell dropped (keep ≥ 2).\n"
            f"Kept cells → ConvNeXt descriptor.", ha="left", va="top")
    ax.text(xt, 14.5, "Step 2 gate (verification): 7×7 locations", ha="left", va="top", fontweight="bold")
    ax.text(xt, 11.0, f"Each of the 49 locations alone, same test;\nbest < {mod.FINE_FLOOR:.2f} → unseen (red).\n"
            f"≥ {mod.FINE_GATE_MIN} unseen → LoFTR checks the top 30\n(≥ 15 inliers) instead of the top 7 (≥ 20).",
            ha="left", va="top")
    RF.save(fig, "fig_alg_grids")


def figs_step1(qname="IMG_6664.jpg", gname="IMG_7183.jpg"):
    """Only the Step 1 figures (no LoFTR): grids, cells, retrieval, fusion."""
    mod, M, sa, xydb, xy_of = setup(); res = {}
    for nm in (qname, gname):
        r = sa[sa.file_name == nm].iloc[0]
        img = ImageOps.exif_transpose(Image.open(EX.SAMP / nm)).convert("RGB")
        res[nm] = (img, analyse(mod, M, img, xy_of(r.Latitude, r.Longitude), xydb, with_loftr=False))
    (img, a), (gi, ga) = res[qname], res[gname]
    fig_grids(M, mod, img, a)
    fig_cells(M, mod, [(qname.split(".")[0], img, a), (gname.split(".")[0], gi, ga)])
    fig_retrieval(M, img, a)
    fig_fusion(a, qname.split(".")[0])


def fig_retrieval(M, img, a):
    fig = plt.figure(figsize=(RF.FULL, 2.75))
    outer = fig.add_gridspec(1, 2, width_ratios=[0.95, 6], wspace=0.05, left=0, right=1, bottom=0, top=0.93)
    ax = fig.add_subplot(outer[0].subgridspec(2, 1, hspace=0.3)[0]); ax.imshow(q224(M, img)); ax.set_axis_off()
    ax.set_title("query photo", loc="left")
    inner = outer[1].subgridspec(2, 2, wspace=0.08, hspace=0.3)
    rows = [(BR[0][0], np.argsort(-a["raw"][0])), (BR[1][0], np.argsort(-a["raw"][1])),
            (BR[2][0], np.argsort(-a["raw"][2])), ("fused (z-score sum)", a["order"])]
    letters = "abcd"
    for b, (name, order) in enumerate(rows):
        g = inner[b // 2, b % 2].subgridspec(1, 3, wspace=0.04)
        for r in range(3):
            ax = fig.add_subplot(g[r]); i = int(order[r])
            ax.imshow(db_rgb(M, i), aspect="auto"); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True); sp.set_linewidth(1.4 if b == 3 else 0.6); sp.set_color("black")
            ax.set_xlabel(f"rank {r + 1}: {a['dist'][i]:.1f} m", labelpad=2)
            if r == 0:
                ax.set_title(f"({letters[b]}) {name}", loc="left")
    RF.save(fig, "fig_alg_retrieval")


def fig_fusion(a, name):
    fig, axs = plt.subplots(1, 2, figsize=(RF.FULL, 2.45), gridspec_kw=dict(width_ratios=[1, 1.35]), layout="constrained")
    ax = axs[0]
    bins = np.linspace(min(r.min() for r in a["raw"]), max(r.max() for r in a["raw"]), 60)
    for (lab, c), r in zip(BR, a["raw"]):
        ax.hist(r, bins=bins, histtype="step", color=c, lw=1.2, label=f"{ {'ConvNeXt': 'ConvNeXt', 'SALAD': 'SALAD', 'patch': 'VLAD'}[lab.split(' ')[0]]}: mean {r.mean() + 0:.2f}, sd {r.std(ddof=1):.2f}".replace("-0.00", "0.00"))
    ax.set_xlabel("cosine similarity of the query to each of my photos"); ax.set_ylabel("my photos")
    ax.set_title("(a) raw scores have different scales", loc="left")
    ax.legend(loc="upper right", handlelength=1.4, borderaxespad=0)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.5)
    ax = axs[1]; top = a["order"][:8]
    left = np.zeros(len(top))
    for (lab, c), z in zip(BR, a["zs"]):
        v = z[top]; ax.barh(np.arange(len(top)), v, left=left, color=c, height=0.62, label=lab.split(" (")[0],
                            edgecolor="white", lw=0.5)
        left += v
    for y, i in enumerate(top):
        ax.text(left[y] + 0.15, y, f"{a['fused'][i]:.1f}", va="center")
    ax.set_yticks(np.arange(len(top)), [f"rank {k + 1} ({a['dist'][i]:.1f} m)" for k, i in enumerate(top)])
    ax.invert_yaxis(); ax.set_xlim(0, left.max() * 1.6)
    ax.set_xlabel("fused score = sum of the three z-scores")
    ax.set_title(f"(b) top 8 of my photos for {name}; brackets: distance to the truth", loc="left")
    ax.legend(loc="lower right", handlelength=1.2, borderaxespad=0)
    RF.save(fig, "fig_alg_fusion")


def fig_verify(a, true_xy, xydb, name):
    fig, axs = plt.subplots(1, 2, figsize=(RF.FULL, 2.55), gridspec_kw=dict(width_ratios=[1.25, 1]), layout="constrained")
    ax = axs[0]; n = len(a["cands"]); x = np.arange(n)
    ax.bar(x, a["inl"], color=[RF.GREEN if s else RF.GREY for s in a["sel"]], width=0.62)
    for xi, v in zip(x, a["inl"]):
        ax.text(xi, v + 1, f"{int(v)}", ha="center", va="bottom")
    ax.axhline(a["m"], color=K_, lw=0.8, ls="--")
    ax.set_xlim(-0.6, n - 0.4)
    ax.text(n - 0.3, a["m"], f"minimum\n{a['m']}", ha="left", va="center")
    if a["thr"] > a["m"]:
        ax.axhline(a["thr"], color=K_, lw=0.8, ls=":")
        ax.text(n - 0.3, a["thr"], f"half of\nthe best\n({a['thr']:.0f})", ha="left", va="center")
    ax.set_xticks(x, [f"{k + 1}\n{a['dist'][c]:.0f} m" for k, c in enumerate(a["cands"])])
    ax.set_xlabel("fused rank (distance of that photo to the truth)"); ax.set_ylabel("RANSAC inliers")
    ax.set_ylim(0, a["inl"].max() * 1.32)
    ax.set_title(f"(a) LoFTR + RANSAC on the top {n}; green: verified", loc="left")
    ax = axs[1]; o = true_xy
    P = xydb[a["cands"]] - o
    ax.scatter(P[~a["sel"], 0], P[~a["sel"], 1], s=14, color=RF.GREY, zorder=2, label="rejected candidate")
    ax.scatter(P[a["sel"], 0], P[a["sel"], 1], s=a["inl"][a["sel"]] * 2.2, color=RF.GREEN, zorder=3,
               label="verified (area ~ inliers)")
    pr, fb = a["pred"] - o, a["fallback"] - o
    ax.scatter([0], [0], marker="*", s=90, color="black", zorder=4, label="true position")
    ax.scatter([pr[0]], [pr[1]], marker="X", s=55, color=RF.RED, zorder=5,
               label=f"prediction ({np.linalg.norm(pr):.1f} m off)")
    ax.scatter([fb[0]], [fb[1]], marker="o", s=40, facecolor="white", edgecolor=RF.RED, lw=1.2, zorder=4,
               label=f"fallback, top-3 softmax ({np.linalg.norm(fb):.1f} m)")
    lim = max(12, np.abs(np.r_[P.ravel(), pr, fb]).max() * 1.15)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.axhline(0, color="#d9d9d9", lw=0.5, zorder=0); ax.axvline(0, color="#d9d9d9", lw=0.5, zorder=0)
    ax.set_xlabel("east (m)"); ax.set_ylabel("north (m)")
    ax.set_title("(b) positions relative to the truth", loc="left")
    lg = ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), handletextpad=0.3, borderaxespad=0.2, scatterpoints=1)
    for h in lg.legend_handles:
        h.set_sizes([30])
    RF.save(fig, "fig_alg_verify")


K_ = "black"


def main(qname="IMG_6664.jpg", vname="IMG_7088.jpg", gname="IMG_7183.jpg"):
    mod, M, sa, xydb, xy_of = setup()
    res, lines = {}, []
    for nm in dict.fromkeys([qname, vname, gname]):
        r = sa[sa.file_name == nm].iloc[0]; true = xy_of(r.Latitude, r.Longitude)
        img = ImageOps.exif_transpose(Image.open(EX.SAMP / nm)).convert("RGB")
        a = analyse(mod, M, img, true, xydb); res[nm] = (img, a, true)
        lines.append(f"{nm}: cells {np.round(a['cell'], 3).tolist()} keep {a['keep'].astype(int).tolist()} "
                     f"unseen {a['unseen']}/49 gated {a['gated']}")
        for (lab, _), raw in zip(BR, a["raw"]):
            o = np.argsort(-raw)[:3]
            lines.append(f"  {lab}: mean {raw.mean():.3f} sd {raw.std(ddof=1):.3f} top3 {o.tolist()} "
                         f"dist {np.round(a['dist'][o], 1).tolist()}")
        lines.append(f"  fused top8 {a['order'][:8].tolist()} dist {np.round(a['dist'][a['order'][:8]], 1).tolist()} "
                     f"score {np.round(a['fused'][a['order'][:8]], 2).tolist()}")
        lines.append(f"  shortlist K={a['K']} inliers {a['inl'].astype(int).tolist()} min {a['m']} thr {a['thr']:.1f} "
                     f"selected {a['sel'].astype(int).tolist()} -> error {np.linalg.norm(a['pred'] - true):.2f} m; "
                     f"fallback weights {np.round(a['fb_w'], 3).tolist()} error {np.linalg.norm(a['fallback'] - true):.2f} m")
    txt = "\n".join(lines); print(txt)
    (EX.RES / "alg_walkthrough_out.txt").write_text(txt + "\n", encoding="utf-8")
    img, a, true = res[qname]
    pd.DataFrame(dict(rank=np.arange(1, 9), db_index=a["order"][:8], dist_m=np.round(a["dist"][a["order"][:8]], 2),
                      z_convnext=np.round(a["zs"][0][a["order"][:8]], 3), z_salad=np.round(a["zs"][1][a["order"][:8]], 3),
                      z_vlad=np.round(a["zs"][2][a["order"][:8]], 3), fused=np.round(a["fused"][a["order"][:8]], 3))
                 ).to_csv(EX.RES / "alg_walkthrough.csv", index=False)
    gi, ga, _ = res[gname]
    fig_cells(M, mod, [(qname.split(".")[0], img, a), (gname.split(".")[0], gi, ga)])
    fig_retrieval(M, img, a)
    fig_fusion(a, qname.split(".")[0])
    vi, va, vt = res[vname]
    fig_verify(va, vt, xydb, vname.split(".")[0])

if __name__ == "__main__":
    if sys.argv[1:2] == ["diag"]:
        diag()
    elif sys.argv[1:2] == ["step1"]:
        figs_step1()
    else:
        main(*sys.argv[1:])
