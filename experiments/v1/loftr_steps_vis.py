"""Picture of the intermediate steps of submission_loftr for the gated sample photos.
For each gated sample: (1) never-seen 3x3 cells (red) of knn_mask, (2) LoFTR matches with the candidate that gets the
most inliers and with one wrong candidate (> 30 m away): green = RANSAC inliers, red = rejected matches.
Uses submission_loftr/model.py + model.pt exactly as submitted. CPU only.
Output: report_materials/results/loftr_steps_<sample>.jpg
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe loftr_steps_vis.py
"""
import importlib.util, io, math, sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps, ImageDraw

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
SUB = ROOT / "submission_loftr"; SAMP = ROOT / "5190 final template" / "train"
OUT = ROOT / "report_materials" / "results"
R_EARTH = 6371000.0


def main():
    spec = importlib.util.spec_from_file_location("sub_loftr", SUB / "model.py")
    mod = importlib.util.module_from_spec(spec); sys.modules["sub_loftr"] = mod; spec.loader.exec_module(mod)
    sp = importlib.util.spec_from_file_location("sub_pre", SUB / "preprocess.py")
    pre = importlib.util.module_from_spec(sp); sp.loader.exec_module(pre)
    M = mod.Model(SUB / "model.pt").eval(); net = M.model; cfg = M.cfg
    lat0, lon0 = cfg["origin"]; xydb = net.db_xy.numpy().astype(np.float64) * cfg["scale_m"]
    sa = pd.read_csv(SAMP / "metadata.csv")

    def db_grey(i):
        off = net.db_jpeg_off; b = net.db_jpeg[int(off[i]):int(off[i + 1])].numpy().tobytes()
        return np.asarray(Image.open(io.BytesIO(b)).convert("L"), dtype=np.uint8)

    def matches(gq, gc):
        with torch.no_grad():
            out = net.loftr({"features0": net.loftr.extract_features(M._t(gq)),
                             "features1": net.loftr.extract_features(M._t(gc))})
        k = out["confidence"] >= 0.5
        p0, p1 = out["keypoints0"][k].numpy(), out["keypoints1"][k].numpy()
        inl = np.zeros(len(p0), bool)
        if len(p0) >= 8:
            cv2.setRNGSeed(0)
            _, m = cv2.findFundamentalMat(p0.astype(np.float32), p1.astype(np.float32), cv2.FM_RANSAC, 1.5, 0.999, 5000)
            if m is not None:
                inl = m.ravel().astype(bool)
        return p0, p1, inl

    def pair_panel(gq, gc, p0, p1, inl, title):
        S = 2                                                            # draw at 2x for readability
        a = Image.fromarray(gq).convert("RGB").resize((gq.shape[1] * S, gq.shape[0] * S))
        b = Image.fromarray(gc).convert("RGB").resize((gc.shape[1] * S, gc.shape[0] * S))
        H = max(a.height, b.height); gap = 20
        im = Image.new("RGB", (a.width + gap + b.width, H + 28), "white")
        im.paste(a, (0, 28)); im.paste(b, (a.width + gap, 28))
        d = ImageDraw.Draw(im)
        for ok in (False, True):                                         # rejected first, inliers on top
            for (x0, y0), (x1, y1), good in zip(p0, p1, inl):
                if good != ok:
                    continue
                c = (40, 170, 60) if good else (220, 60, 60)
                d.line([(x0 * S, y0 * S + 28), (x1 * S + a.width + gap, y1 * S + 28)], fill=c, width=2 if good else 1)
        d.text((6, 8), title, fill="black")
        return im

    for i, f in enumerate(sa.file_name):
        img = ImageOps.exif_transpose(Image.open(SAMP / f)).convert("RGB")
        x = M._prepare(img)[None]
        with torch.no_grad():
            f4 = net.backbone.features(x); keep = net.keep_cells(f4)[0].numpy()
            pos, kept, sims = net(x)
        if int(kept[0]) > cfg["gate_max_kept"]:
            continue
        true = np.array([R_EARTH * math.radians(sa.Longitude[i] - lon0) * math.cos(math.radians(lat0)),
                         R_EARTH * math.radians(sa.Latitude[i] - lat0)])
        gq = pre.grey_for_sift(img)
        short = sims[0].topk(cfg["shortlist"]).indices.tolist()
        res = [(c, *matches(gq, db_grey(c))) for c in short]
        counts = [int(r[3].sum()) for r in res]
        jb = int(np.argmax(counts))
        dist = [float(np.linalg.norm(xydb[c] - true)) for c in short]
        wrong = [j for j in np.argsort(counts)[::-1] if dist[j] > 30 and j != jb]
        jw = wrong[0] if wrong else (jb + 1) % len(short)

        # panel 1: never-seen cells
        q = img.resize((256, round(256 * img.height / img.width)) if img.width >= img.height
                       else (round(256 * img.width / img.height), 256)).resize((img.width * 512 // max(img.size),
                                                                                img.height * 512 // max(img.size)))
        ov = q.copy(); d = ImageDraw.Draw(ov, "RGBA"); W, H = q.size
        for c in range(9):
            r_, k_ = divmod(c, 3)
            box = [k_ * W / 3, r_ * H / 3, (k_ + 1) * W / 3, (r_ + 1) * H / 3]
            if not keep[c]:
                d.rectangle(box, fill=(220, 40, 40, 90))
            d.rectangle(box, outline=(255, 255, 255, 200), width=2)
        p1 = Image.new("RGB", (W, H + 28), "white"); p1.paste(ov, (0, 28))
        ImageDraw.Draw(p1).text((6, 8), f"1) knn_mask: red = never-seen cells ({9 - int(kept[0])}/9) -> run LoFTR", fill="black")

        rb, rw = res[jb], res[jw]
        used = counts[jb] >= cfg["loftr_min_inliers"]
        p2 = pair_panel(gq, db_grey(rb[0]), rb[1], rb[2], rb[3],
                        f"2) most inliers: {counts[jb]} green of {len(rb[1])} matches, photo {dist[jb]:.1f} m from truth"
                        + ("  -> used (>= 15)" if used else "  -> not used (< 15)"))
        p3 = pair_panel(gq, db_grey(rw[0]), rw[1], rw[2], rw[3],
                        f"3) a wrong place ({dist[jw]:.0f} m away): {counts[jw]} green of {len(rw[1])} matches")
        Wt = max(p.width for p in (p1, p2, p3))
        sheet = Image.new("RGB", (Wt, p1.height + p2.height + p3.height + 24), "white")
        y = 0
        for p in (p1, p2, p3):
            sheet.paste(p, (0, y)); y += p.height + 12
        sheet.save(OUT / f"loftr_steps_{Path(f).stem}.jpg", quality=90)
        print(f"{f}: kept {int(kept[0])}/9, best {counts[jb]} inliers at {dist[jb]:.1f} m, wrong example {counts[jw]} at {dist[jw]:.0f} m")


if __name__ == "__main__":
    main()
