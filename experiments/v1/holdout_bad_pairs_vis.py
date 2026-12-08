"""Pictures of the holdout photos that stay > 25 m off after LoFTR although a photo within 10 m is among the 30
candidates: for each, (top) held-out photo vs the photo LoFTR chose (most inliers), (bottom) vs the best photo within
10 m. Green = RANSAC inliers, red = rejected LoFTR matches. Same retrieval/LoFTR settings as holdout_loftr_all.py.
Output: report_materials/results/holdout_bad_pair_<n>.jpg
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe holdout_bad_pairs_vis.py
"""
import importlib.util, math, sys, types
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps, ImageDraw

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
ALL, HO = ROOT / "dataset_all" / "train.csv", ROOT / "dataset_holdout"
CKPT = ROOT / "loftr_env" / "torch_home" / "hub" / "checkpoints" / "loftr_outdoor.ckpt"
OUT = ROOT / "report_materials" / "results"
R, K, LONG, M = 6371000.0, 30, 256, 15


def main():
    sys.path.insert(0, str(HERE))
    from loftr_vendor_src import LOFTR_SRC
    al = pd.read_csv(ALL); tr = pd.read_csv(HO / "train.csv"); va = pd.read_csv(HO / "val.csv")
    row = {f: i for i, f in enumerate(al.file_name)}
    itr = np.array([row[f] for f in tr.file_name]); iva = np.array([row[f] for f in va.file_name])
    lat0, lon0 = al.Latitude.mean(), al.Longitude.mean()
    P = np.stack([R * np.radians(al.Longitude - lon0) * math.cos(math.radians(lat0)), R * np.radians(al.Latitude - lat0)], 1)
    load = lambda i: ImageOps.exif_transpose(Image.open(ALL.parent / al.file_name[i])).convert("RGB")
    spec = importlib.util.spec_from_file_location("dho", HERE / "runs" / "D_ho" / "model.py")
    mod = importlib.util.module_from_spec(spec); sys.modules["dho"] = mod; spec.loader.exec_module(mod)
    m = mod.Model(HERE / "runs" / "D_ho" / "model.pt").eval(); bb = m.model.backbone
    with torch.no_grad():
        D = torch.cat([F.normalize(bb.classifier(bb.avgpool(bb.features(torch.stack(
            [m._prepare(load(i)) for i in range(s, min(s + 32, len(al)))]).float()))).float(), dim=1)
            for s in range(0, len(al), 32)]).numpy()
    dn = np.load(HERE / "dino_cls448.npz")["db"]
    z = lambda S: (S - S.mean(1, keepdims=True)) / S.std(1, keepdims=True)
    S = z(D[iva] @ D[itr].T) + z(dn[iva] @ dn[itr].T)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lm = types.ModuleType("lv"); exec(compile(LOFTR_SRC, "lv", "exec"), lm.__dict__)
    lf = lm.LoFTR(pretrained=None); lf.load_state_dict(torch.load(CKPT, map_location="cpu")["state_dict"])
    lf = lf.eval().to(dev)

    def grey(i):
        g = load(i).convert("L"); s = LONG / max(g.size)
        g = g.resize((round(g.size[0] * s), round(g.size[1] * s)), Image.BICUBIC) if s < 1 else g
        return np.asarray(g, dtype=np.uint8)

    T = lambda g: torch.from_numpy(g.astype(np.float32) / 255.0)[None, None].to(dev)

    @torch.no_grad()
    def match(gq, gc):
        o = lf({"image0": T(gq), "image1": T(gc)}); k = o["confidence"] >= 0.5
        p0, p1 = o["keypoints0"][k].cpu().numpy(), o["keypoints1"][k].cpu().numpy()
        inl = np.zeros(len(p0), bool)
        if len(p0) >= 8:
            cv2.setRNGSeed(0)
            _, mk = cv2.findFundamentalMat(p0.astype(np.float32), p1.astype(np.float32), cv2.FM_RANSAC, 1.5, 0.999, 5000)
            if mk is not None:
                inl = mk.ravel().astype(bool)
        return p0, p1, inl

    def panel(gq, gc, p0, p1, inl, title):
        S2 = 2
        a = Image.fromarray(gq).convert("RGB").resize((gq.shape[1] * S2, gq.shape[0] * S2))
        b = Image.fromarray(gc).convert("RGB").resize((gc.shape[1] * S2, gc.shape[0] * S2))
        gap = 16; im = Image.new("RGB", (a.width + gap + b.width, max(a.height, b.height) + 26), "white")
        im.paste(a, (0, 26)); im.paste(b, (a.width + gap, 26)); d = ImageDraw.Draw(im)
        for ok in (False, True):
            for (x0, y0), (x1, y1), g in zip(p0, p1, inl):
                if g == ok:
                    d.line([(x0 * S2, y0 * S2 + 26), (x1 * S2 + a.width + gap, y1 * S2 + 26)],
                           fill=(40, 170, 60) if g else (220, 60, 60), width=2 if g else 1)
        d.text((4, 6), title, fill="black")
        return im

    n = 0
    for q in range(len(iva)):
        o = itr[np.argsort(-S[q])[:K]]; gq = grey(iva[q])
        res = [match(gq, grey(c)) for c in o]; v = np.array([int(r[2].sum()) for r in res])
        d = np.linalg.norm(P[o] - P[iva[q]], axis=1); j = int(np.argmax(v)); near = np.where(d < 10)[0]
        if v[j] < M or d[j] <= 25 or len(near) == 0:
            continue
        jn = near[np.argmax(v[near])]; n += 1
        top = panel(gq, grey(o[j]), *res[j], f"held-out photo  vs  LoFTR's choice: {v[j]} inliers, taken {d[j]:.0f} m away "
                                                 f"(rank {j + 1})")
        bot = panel(gq, grey(o[jn]), *res[jn], f"held-out photo  vs  best photo within 10 m: {v[jn]} inliers, taken "
                                                  f"{d[jn]:.1f} m away (rank {jn + 1})")
        sheet = Image.new("RGB", (max(top.width, bot.width), top.height + bot.height + 10), "white")
        sheet.paste(top, (0, 0)); sheet.paste(bot, (0, top.height + 10))
        sheet.save(OUT / f"holdout_bad_pair_{n}.jpg", quality=88)
        print(f"pair {n}: query {Path(al.file_name[iva[q]]).name}, chosen {v[j]} inl at {d[j]:.0f} m, near {v[jn]} inl at {d[jn]:.1f} m")


if __name__ == "__main__":
    main()
