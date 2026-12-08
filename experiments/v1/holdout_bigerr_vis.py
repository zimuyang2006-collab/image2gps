"""Every holdout photo still > 25 m off with the v3 pipeline (retrieval z(D_ho)+z(DINOv2 CLS 448)+z(VLAD 448, vocabulary
on the 984); LoFTR full on top-7; multi-photo rule m=20), with its cause and a picture:
  row: held-out photo | photo(s) the pipeline used (best by inliers) | the database photo nearest to the truth
  cause: (a) nearest database photo > 10 m away (no coverage), (b) a photo within 10 m exists but not in the top-30,
         (c) within 10 m in top-30 but not top-7, (d) in top-7 but LoFTR chose elsewhere, (e) LoFTR not sure -> A wrong
Output: report_materials/results/bigerr_<n>.jpg, v1/holdout_bigerr_vis_out.txt (+ results copy)
Usage (from v1, TORCH_HOME=../dinov2_env/torch_home):  ..\\.venv5190\\Scripts\\python.exe holdout_bigerr_vis.py
"""
import math, sys, types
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
R, LONG, K, M = 6371000.0, 256, 7, 20
sys.path.insert(0, str(HERE))
from dino_vlad import kmeans, vlad, MEAN, STD   # noqa: E402


def main():
    from loftr_vendor_src import LOFTR_SRC
    al = pd.read_csv(ALL); tr = pd.read_csv(HO / "train.csv"); va = pd.read_csv(HO / "val.csv")
    row = {f: i for i, f in enumerate(al.file_name)}
    itr = np.array([row[f] for f in tr.file_name]); iva = np.array([row[f] for f in va.file_name])
    lat0, lon0 = al.Latitude.mean(), al.Longitude.mean()
    P = np.stack([R * np.radians(al.Longitude - lon0) * math.cos(math.radians(lat0)), R * np.radians(al.Latitude - lat0)], 1)
    Dist = np.linalg.norm(P[:, None] - P[None], axis=-1)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    imgs = [ImageOps.exif_transpose(Image.open(ALL.parent / f)).convert("RGB") for f in al.file_name]
    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True).eval().to(dev)

    def dfeat(im, L=448):
        s = L / max(im.size); w = max(14, round(im.width * s / 14) * 14); h = max(14, round(im.height * s / 14) * 14)
        x = torch.from_numpy(np.asarray(im.resize((w, h), Image.BICUBIC), dtype=np.float32) / 255).permute(2, 0, 1)
        with torch.no_grad():
            o = dino.forward_features((((x - MEAN) / STD)[None]).to(dev))
        return F.normalize(o["x_norm_clstoken"][0].float(), dim=0).cpu(), F.normalize(o["x_norm_patchtokens"][0].float(), dim=1).cpu()

    cl, tok = zip(*[dfeat(im) for im in imgs]); CL = torch.stack(cl).numpy()
    torch.manual_seed(0)
    C = kmeans(torch.cat([tok[i][torch.randperm(len(tok[i]))[:100]] for i in itr]), 64)
    V = torch.stack([vlad(t, C) for t in tok]).numpy(); mu = V[itr].mean(0)
    _, _, Vt = np.linalg.svd(V[itr] - mu, full_matrices=False)
    VL = (V - mu) @ Vt[:256].T; VL /= np.linalg.norm(VL, axis=1, keepdims=True)
    CX = np.load(HERE / "feat_dho.npz")["db"]
    z = lambda s: (s - s.mean()) / s.std()

    lm = types.ModuleType("lv"); exec(compile(LOFTR_SRC, "lv", "exec"), lm.__dict__)
    lf = lm.LoFTR(pretrained=None); lf.load_state_dict(torch.load(CKPT, map_location="cpu")["state_dict"])
    lf = lf.eval().to(dev); fc = {}

    def grey(i):
        g = imgs[i].convert("L"); s = LONG / max(g.size)
        g = g.resize((round(g.size[0] * s), round(g.size[1] * s)), Image.BICUBIC) if s < 1 else g
        return torch.from_numpy(np.asarray(g, dtype=np.float32) / 255.0)[None, None].to(dev)

    @torch.no_grad()
    def inl(q, c):
        for i in (q, c):
            if i not in fc:
                fc[i] = lf.extract_features(grey(i))
        o = lf({"features0": fc[q], "features1": fc[c]}); k = o["confidence"] >= 0.5
        a, b = o["keypoints0"][k].cpu().numpy(), o["keypoints1"][k].cpu().numpy()
        if len(a) < 8:
            return 0
        cv2.setRNGSeed(0)
        _, mk = cv2.findFundamentalMat(a.astype(np.float32), b.astype(np.float32), cv2.FM_RANSAC, 1.5, 0.999, 5000)
        return 0 if mk is None else int(mk.sum())

    def thumb(i, label, H=300):
        im = imgs[i].copy(); im = im.resize((round(im.width * H / im.height), H))
        d = ImageDraw.Draw(im); d.rectangle([0, 0, im.width, 34], fill="black"); d.text((4, 3), label, fill="yellow")
        return im

    L = ["holdout photos still > 25 m off with the v3 pipeline", " n  error  cause  details"]
    errs, n = [], 0
    for q in iva:
        s = z(CX[q] @ CX[itr].T) + z(CL[q] @ CL[itr].T) + z(VL[q] @ VL[itr].T)
        o = itr[np.argsort(-s)]; sv = np.sort(s)[::-1]
        w3 = np.exp((sv[:3] - sv[0]) / 0.2); w3 /= w3.sum(); A = w3 @ P[o[:3]]
        v = np.array([inl(q, c) for c in o[:K]], dtype=float); b = v.max()
        if b >= M:
            sel = v >= max(M, b / 2); p = (v[sel] @ P[o[:K][sel]]) / v[sel].sum(); how = "LoFTR"
        else:
            p = A; how = "A"
        e = np.linalg.norm(p - P[q]); errs.append(e)
        if e <= 25:
            continue
        d_all = Dist[q, itr]; nearest = itr[np.argmin(d_all)]; dn = d_all.min()
        d_rank = Dist[q, o]; first10 = int(np.argmax(d_rank < 10)) + 1 if (d_rank < 10).any() else -1
        if dn > 10:
            cause = "a"
        elif first10 > 30:
            cause = "b"
        elif first10 > K:
            cause = "c"
        elif how == "LoFTR":
            cause = "d"
        else:
            cause = "e"
        n += 1
        used = o[int(np.argmax(v))]
        L.append(f" {n:2d} {e:6.1f}  ({cause})   nearest db photo {dn:.1f} m, first within 10 m at rank {first10}, "
                 f"answer by {how}, best inliers {int(b)}")
        tiles = [thumb(q, f"held-out photo, error {e:.0f} m, cause ({cause})"),
                 thumb(used, f"chosen: {Dist[q, used]:.0f} m away, {int(v.max())} inl"),
                 thumb(nearest, f"nearest db photo: {dn:.1f} m away, rank {int(np.where(o == nearest)[0][0]) + 1}")]
        W = sum(t.width for t in tiles) + 20; sheet = Image.new("RGB", (W, 300), "white"); x = 0
        for t in tiles:
            sheet.paste(t, (x, 0)); x += t.width + 10
        sheet.save(OUT / f"bigerr_{n}.jpg", quality=85)
    errs = np.array(errs)
    L.append(f"\nall 96: mean {errs.mean():.2f} m, >25 m {(errs > 25).mean():.1%}, >50 m {(errs > 50).mean():.1%}")
    L.append("causes: (a) no database photo within 10 m, (b) within 10 m exists but not in top-30, (c) in top-30 not top-7,"
             " (d) in top-7 but LoFTR chose elsewhere, (e) LoFTR not sure and answer A wrong")
    out = "\n".join(L); print(out)
    (HERE / "holdout_bigerr_vis_out.txt").write_text(out + "\n", encoding="utf-8")
    (OUT / "holdout_bigerr_vis_out.txt").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
