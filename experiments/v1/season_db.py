"""'Summer' version of the database: foliage / grass hue moved to September green (red brick untouched), descriptors
of the recoloured own photos added; each database photo scores max(original, summer) similarity.
Checks (retrieval only, answer A = top-3 T=0.2, plus rank of the first photo within 10 m):
  10 course samples (September 2024 -- the only data WITH the season gap), v5 models: knn_mask ConvNeXt + SALAD
  holdout (November, no season gap: must not get worse): D_ho ConvNeXt + SALAD, database 984
Output: v1/season_db_out.txt, report_materials/results/season_db_out.txt, report_materials/results/season_examples.jpg
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe season_db.py
"""
import importlib.util, math, sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
ALL, HO, SAMP = ROOT / "dataset_all" / "train.csv", ROOT / "dataset_holdout", ROOT / "5190 final template" / "train"
SUB = ROOT / "submission_v5"; R = 6371000.0


def summer(img: Image.Image, target=45) -> Image.Image:
    a = np.asarray(img.convert("RGB")); hsv = cv2.cvtColor(a, cv2.COLOR_RGB2HSV)
    h = hsv[..., 0].astype(np.int16)
    m = (h >= 22) & (h <= 90) & (hsv[..., 1] >= 60) & (hsv[..., 2] >= 40)
    if m.mean() < 0.01:
        return img
    h[m] = np.clip(h[m] + (target - float(np.median(h[m]))), 0, 179); hsv[..., 0] = h.astype(np.uint8)
    g = m & (h >= 35)
    hsv[..., 1][g] = np.minimum(hsv[..., 1][g] * 0.8, 150).astype(np.uint8)
    hsv[..., 2][g] = np.minimum(hsv[..., 2][g] * 0.8, 180).astype(np.uint8)
    return Image.fromarray(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB))


def main():
    spec = importlib.util.spec_from_file_location("v5", SUB / "model.py")
    mod = importlib.util.module_from_spec(spec); sys.modules["v5"] = mod; spec.loader.exec_module(mod)
    m = mod.Model(SUB / "model.pt").eval(); net = m.model; bb = net.backbone
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); net.to(dev)
    al = pd.read_csv(ALL); sa = pd.read_csv(SAMP / "metadata.csv")
    tr = pd.read_csv(HO / "train.csv"); va = pd.read_csv(HO / "val.csv")
    row = {f: i for i, f in enumerate(al.file_name)}
    itr = np.array([row[f] for f in tr.file_name]); iva = np.array([row[f] for f in va.file_name])
    lat0, lon0 = al.Latitude.mean(), al.Longitude.mean()
    xy = lambda la, lo: np.stack([R * np.radians(np.asarray(lo) - lon0) * math.cos(math.radians(lat0)),
                                  R * np.radians(np.asarray(la) - lat0)], -1)
    P, PQ = xy(al.Latitude, al.Longitude), xy(sa.Latitude, sa.Longitude)
    load = lambda p: ImageOps.exif_transpose(Image.open(p)).convert("RGB")
    db_imgs = [load(ALL.parent / f) for f in al.file_name]; sm_imgs = [summer(im) for im in db_imgs]
    sa_imgs = [load(SAMP / f) for f in sa.file_name]

    @torch.no_grad()
    def cnx_whole(images):        # ConvNeXt whole-image descriptor (as db_feat)
        out = []
        for i in range(0, len(images), 32):
            x = torch.stack([m._prepare(im) for im in images[i:i + 32]]).float().to(dev)
            out.append(F.normalize(bb.classifier(bb.avgpool(bb.features(x))).float(), dim=1).cpu())
        return torch.cat(out).numpy()

    @torch.no_grad()
    def salad(images):
        out = []
        for i in range(0, len(images), 16):
            x = torch.stack([mod.salad_input(im) for im in images[i:i + 16]]).to(dev)
            out.append(F.normalize(net.salad(x).float(), dim=1).cpu())
        return torch.cat(out).numpy()

    Dc, Dc_s = net.db_feat.float().cpu().numpy(), cnx_whole(sm_imgs)
    Ds, Ds_s = net.db_salad.float().cpu().numpy(), salad(sm_imgs)
    with torch.no_grad():
        x = torch.stack([m._prepare(im) for im in sa_imgs]).float().to(dev)
        Qc = net(x)[2].float().cpu().numpy()                    # knn_mask similarities to db_feat (masked descriptor)
        # masked query descriptor itself, to score against the summer db too
        f4 = bb.features(x); keep = net.keep_cells(f4)
        a = (keep.float() @ net.area.flatten(1)).clamp(max=1).view(-1, 1, 7, 7)
        qd = F.normalize(bb.classifier((f4 * a).sum((2, 3), keepdim=True) / a.sum((2, 3), keepdim=True)).float(), dim=1).cpu().numpy()
    Qs = salad(sa_imgs)
    z = lambda S: (S - S.mean(1, keepdims=True)) / S.std(1, keepdims=True)

    def report(name, S, T, DB):
        o = np.argsort(-S, 1); res = []
        for q in range(len(S)):
            d = np.linalg.norm(P[DB[o[q]]] - T[q], axis=1); rk = int(np.argmax(d < 10)) + 1 if (d < 10).any() else -1
            v = S[q, o[q, :3]]; w = np.exp((v - v.max()) / 0.2); w /= w.sum()
            res.append((np.linalg.norm(w @ P[DB[o[q, :3]]] - T[q]), rk))
        e = np.array([r[0] for r in res]); rk = np.array([r[1] for r in res])
        return (f" {name:34s} A mean {e.mean():6.2f}  median {np.median(e):6.2f}  >25m {(e > 25).mean():5.1%}  "
                f"R@1 {(rk == 1).mean():5.1%}  ranks " + " ".join(str(r) for r in rk[:10]))

    allidx = np.arange(len(al))
    L = ["=== 10 course samples (September 2024; database = 1080 own photos, v5 models) ==="]
    S_o = z(qd @ Dc.T) + z(Qs @ Ds.T)
    S_m = z(np.maximum(qd @ Dc.T, qd @ Dc_s.T)) + z(np.maximum(Qs @ Ds.T, Qs @ Ds_s.T))
    S_only_sal = z(qd @ Dc.T) + z(np.maximum(Qs @ Ds.T, Qs @ Ds_s.T))
    L += [report("original database", S_o, PQ, allidx), report("max(original, summer)", S_m, PQ, allidx),
          report("summer only for SALAD", S_only_sal, PQ, allidx)]
    # holdout (no season gap): ConvNeXt D_ho + SALAD, database 984
    Dh = np.load(HERE / "feat_dho.npz")["db"]
    spec2 = importlib.util.spec_from_file_location("dho", HERE / "runs" / "D_ho" / "model.py")
    mod2 = importlib.util.module_from_spec(spec2); sys.modules["dho"] = mod2; spec2.loader.exec_module(mod2)
    m2 = mod2.Model(HERE / "runs" / "D_ho" / "model.pt").eval(); bb2 = m2.model.backbone.to(dev)
    with torch.no_grad():
        Dh_s = torch.cat([F.normalize(bb2.classifier(bb2.avgpool(bb2.features(torch.stack(
            [m2._prepare(im) for im in sm_imgs[i:i + 32]]).float().to(dev)))).float(), dim=1).cpu()
            for i in range(0, len(sm_imgs), 32)]).numpy()
    Hs = z(Dh[iva] @ Dh[itr].T) + z(Ds[iva] @ Ds[itr].T)
    Hm = z(np.maximum(Dh[iva] @ Dh[itr].T, Dh[iva] @ Dh_s[itr].T)) + z(np.maximum(Ds[iva] @ Ds[itr].T, Ds[iva] @ Ds_s[itr].T))
    L += ["", "=== holdout (November photos, no season gap; database 984) -- must not get worse ===",
          report("original database", Hs, P[iva], itr), report("max(original, summer)", Hm, P[iva], itr)]
    out = "\n".join(L); print(out)
    (HERE / "season_db_out.txt").write_text(out + "\n", encoding="utf-8")
    (ROOT / "report_materials" / "results" / "season_db_out.txt").write_text(out + "\n", encoding="utf-8")
    ex = Image.new("RGB", (4 * 192, 2 * 256), "white")
    for k, i in enumerate([5, 120, 400, 800]):
        ex.paste(db_imgs[i].resize((192, 256)), (k * 192, 0)); ex.paste(sm_imgs[i].resize((192, 256)), (k * 192, 256))
    ex.save(ROOT / "report_materials" / "results" / "season_examples.jpg")


if __name__ == "__main__":
    main()
