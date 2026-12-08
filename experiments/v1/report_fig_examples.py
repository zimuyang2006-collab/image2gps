"""Qualitative figures with the final submission (submission_v8b, CPU, exactly as submitted):
  report/figures/fig_verify_example.{pdf,png} : one course sample: (a) 3x3 cells dropped as never seen, (b) LoFTR matches with
      the verified database photo (green = RANSAC inliers, red = rejected), (c) a wrong retrieval candidate
  report/figures/fig_sample_predictions.{pdf,png} : the 10 course samples, thumbnail + error
  report_materials/results/sample_predictions.csv  : file, truth, prediction, error, gated, best inliers
  report/figures/src/map_samples.html (+ .png via headless Edge): truth vs prediction on the map
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe report_fig_examples.py [sample file name, default IMG_7183.jpg]
"""
import importlib.util, json, math, sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402
import torch                      # noqa: E402
import torch.nn.functional as F   # noqa: E402
from PIL import Image, ImageOps   # noqa: E402

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import report_figures_v2 as RF    # noqa: E402  (style, save(), colours)
import report_maps as RM          # noqa: E402  (headless Edge screenshot)

SUB = ROOT / "submission_v8b"; SAMP = ROOT / "5190 final template" / "train"
RES = ROOT / "report_materials" / "results"; FIG = ROOT / "report" / "figures"
R_EARTH = 6371000.0


def load():
    spec = importlib.util.spec_from_file_location("v8b_final", SUB / "model.py")
    mod = importlib.util.module_from_spec(spec); sys.modules["v8b_final"] = mod; spec.loader.exec_module(mod)
    M = mod.Model(SUB / "model.pt").eval(); M.model.dequantize(); M._dq_done = True
    return mod, M


def hav(a, b):
    a, b = np.radians(a), np.radians(b)
    h = np.sin((b[0] - a[0]) / 2) ** 2 + np.cos(a[0]) * np.cos(b[0]) * np.sin((b[1] - a[1]) / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(h))


@torch.no_grad()
def fused_order(mod, M, img):
    """Same computation as Model.predict up to the candidate order (fused z-scores)."""
    net = M.model; x = M._prepare(img)[None].float()
    f4 = net.backbone.features(x); keep = net.keep_cells(f4)[0].numpy(); unseen = int(net.never_seen_fine(f4)[0])
    _, _, s_cnx = net(x)
    s_salad = F.normalize(net.salad(M._salad_x(img)[None].float()).float(), dim=1) @ net.db_salad.float().t()
    tok = net.dino.forward_features(M._dino_x(img)[None].float())["x_norm_patchtokens"][0]
    s_vlad = net.vlad_embed(tok)[None] @ net.db_vlad.float().t()
    z = lambda S: (S - S.mean(1, keepdim=True)) / S.std(1, keepdim=True)
    sims = (z(s_cnx.float()) + z(s_vlad) + z(s_salad))[0]
    return keep, unseen, sims.argsort(descending=True).tolist()


@torch.no_grad()
def match(M, gq, gc):
    net = M.model
    out = net.loftr({"features0": net.loftr.extract_features(M._t(gq)), "features1": net.loftr.extract_features(M._t(gc))})
    k = out["confidence"] >= 0.5
    p0, p1 = out["keypoints0"][k].numpy(), out["keypoints1"][k].numpy()
    inl = np.zeros(len(p0), bool)
    if len(p0) >= 8:
        cv2.setRNGSeed(0)
        _, m = cv2.findFundamentalMat(p0.astype(np.float32), p1.astype(np.float32), cv2.FM_RANSAC, 1.5, 0.999, 5000)
        if m is not None:
            inl = m.ravel().astype(bool)
    return p0, p1, inl


def pair(ax, gq, gc, p0, p1, inl, title):
    gap = 12; W = gq.shape[1]
    H = max(gq.shape[0], gc.shape[0])
    canvas = np.full((H, W + gap + gc.shape[1]), 255, np.uint8)
    canvas[:gq.shape[0], :W] = gq; canvas[:gc.shape[0], W + gap:] = gc
    ax.imshow(canvas, cmap="gray", vmin=0, vmax=255); ax.set_axis_off()
    for good in (False, True):
        s = inl == good
        for (x0, y0), (x1, y1) in zip(p0[s], p1[s]):
            ax.plot([x0, x1 + W + gap], [y0, y1], color=RF.GREEN if good else RF.RED, lw=0.6 if good else 0.35)
    ax.set_title(title, loc="left")


def main(name="IMG_7183.jpg"):
    mod, M = load(); net = M.model; cfg = M.cfg
    sa = pd.read_csv(SAMP / "metadata.csv")
    lat0, lon0 = cfg["origin"]
    xydb = net.db_xy.numpy().astype(np.float64) * cfg["scale_m"]

    def xy_of(lat, lon):
        return np.array([R_EARTH * math.radians(lon - lon0) * math.cos(math.radians(lat0)), R_EARTH * math.radians(lat - lat0)])

    # ---- predictions for all 10 samples (exactly Model.predict) + per-sample diagnostics
    rows = []
    for _, r in sa.iterrows():
        img = ImageOps.exif_transpose(Image.open(SAMP / r.file_name)).convert("RGB")
        pred = M.predict([img])[0]
        keep, unseen, order = fused_order(mod, M, img)
        gated = unseen >= mod.FINE_GATE_MIN
        rows.append(dict(file_name=r.file_name, lat=r.Latitude, lon=r.Longitude, pred_lat=pred[0], pred_lon=pred[1],
                         error_m=round(float(hav([r.Latitude, r.Longitude], pred)), 2), unseen_of_49=unseen, gated=gated,
                         cells_dropped=int(9 - keep.sum())))
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows); df.to_csv(RES / "sample_predictions.csv", index=False)
    print(f"mean {df.error_m.mean():.2f} m, median {df.error_m.median():.2f} m")

    # ---- verification example
    img = ImageOps.exif_transpose(Image.open(SAMP / name)).convert("RGB")
    r = sa[sa.file_name == name].iloc[0]; true = xy_of(r.Latitude, r.Longitude)
    keep, unseen, order = fused_order(mod, M, img)
    gated = unseen >= mod.FINE_GATE_MIN
    K, L = (mod.SHORT_GATED, mod.LOFTR_LONG_GATED) if gated else (mod.SHORT_ALL, mod.LOFTR_LONG_ALL)
    cands = order[:K]; gq = M._grey(img, L)
    res = [(c, *match(M, gq, M._db_grey(c, L))) for c in cands]
    cnt = [int(t[3].sum()) for t in res]; dist = [float(np.linalg.norm(xydb[c] - true)) for c in cands]
    jb = int(np.argmax(cnt))
    jw = next((j for j in range(len(cands)) if dist[j] > 30), (jb + 1) % len(cands))   # highest-ranked wrong place
    err = float(df.loc[df.file_name == name, "error_m"].iloc[0])

    fig = plt.figure(figsize=(RF.FULL, 2.75))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.62, 1.25, 1.25], wspace=0.08, left=0, right=1, bottom=0, top=0.86)
    a0 = fig.add_subplot(gs[0]); q = np.asarray(M._pil224(img).resize((240, 320), Image.BICUBIC))
    a0.imshow(q); a0.set_axis_off(); Hq, Wq = q.shape[:2]
    for c in range(9):
        rr, kk = divmod(c, 3)
        if not keep[c]:
            x0_, y0_, w_, h_ = kk * Wq / 3, rr * Hq / 3, Wq / 3, Hq / 3     # dropped cell: red cross, no fill
            a0.plot([x0_ + 8, x0_ + w_ - 8], [y0_ + 8, y0_ + h_ - 8], color=RF.RED, lw=1.0)
            a0.plot([x0_ + 8, x0_ + w_ - 8], [y0_ + h_ - 8, y0_ + 8], color=RF.RED, lw=1.0)
        a0.add_patch(plt.Rectangle((kk * Wq / 3, rr * Hq / 3), Wq / 3, Hq / 3, fc="none", ec="white", lw=0.8))
    a0.set_title(f"(a) query: {9 - int(keep.sum())}/9 cells\nunseen (red ×); {unseen}/49\n"
                 f"locations unseen → {'top-30' if gated else 'top-7'}", loc="left")
    b = res[jb]
    pair(fig.add_subplot(gs[1]), gq, M._db_grey(b[0], L), b[1], b[2], b[3],
         f"(b) rank {jb + 1}: {cnt[jb]} inliers of {len(b[1])} matches;\n"
         f"photo {dist[jb]:.1f} m from the truth → verified")
    w = res[jw]
    pair(fig.add_subplot(gs[2]), gq, M._db_grey(w[0], L), w[1], w[2], w[3],
         f"(c) rank {jw + 1}: {cnt[jw]} inliers of {len(w[1])} matches;\n"
         f"wrong place {dist[jw]:.0f} m away → rejected")
    RF.save(fig, "fig_verify_example")
    print(f"{name}: gated {gated}, best rank {jb + 1} ({cnt[jb]} inl, {dist[jb]:.1f} m), wrong rank {jw + 1} "
          f"({cnt[jw]} inl, {dist[jw]:.0f} m); final error {err:.2f} m")

    # ---- the 10 samples: thumbnails + error
    fig, axs = plt.subplots(2, 5, figsize=(4.7, 3.0), gridspec_kw=dict(wspace=0.04, hspace=0.14, left=0, right=1, bottom=0, top=0.94))
    for ax, (_, rw) in zip(axs.ravel(), df.iterrows()):
        im = ImageOps.exif_transpose(Image.open(SAMP / rw.file_name)).convert("RGB"); im.thumbnail((300, 400))
        ax.imshow(im); ax.set_axis_off()
        ax.set_title(f"{rw.error_m:.1f} m" + (" (gated)" if rw.gated else ""), pad=2)
    RF.save(fig, "fig_sample_predictions")

    # ---- map: truth vs prediction
    data = dict(region=RM.REGION, s=[[round(a, 7), round(b, 7), round(c, 7), round(d, 7), round(e, 1)] for a, b, c, d, e in
                                    zip(df.lat, df.lon, df.pred_lat, df.pred_lon, df.error_m)])
    html = RM.HEAD + """
const D = __DATA__;
const map = L.map('map', {zoomControl: false, zoomSnap: 0.1});
L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {maxZoom: 21, maxNativeZoom: 19, attribution: '&copy; OpenStreetMap contributors'}).addTo(map);
map.fitBounds(D.region, {padding: [30, 30]});
L.polygon(D.region, {color: '#222', weight: 2, dashArray: '8 6', fill: false}).addTo(map);
for (const s of D.s) {
  L.polyline([[s[0], s[1]], [s[2], s[3]]], {color: '#d62728', weight: 2.5}).addTo(map);
  L.circleMarker([s[0], s[1]], {radius: 6, color: '#fff', weight: 1.5, fillColor: '#222', fillOpacity: 1}).addTo(map);
  L.circleMarker([s[2], s[3]], {radius: 6, color: '#fff', weight: 1.5, fillColor: '#d62728', fillOpacity: 1}).addTo(map);
}
L.control.scale({imperial: false, position: 'bottomleft', maxWidth: 160}).addTo(map);
</script></body></html>"""
    (FIG / "src" / "map_samples.html").write_text(html.replace("__DATA__", json.dumps(data)), encoding="utf-8")
    RM.shoot(FIG / "src" / "map_samples.html", FIG / "src" / "map_samples.png", 1300, 1400)


if __name__ == "__main__":
    main(*sys.argv[1:])
