"""Read-only experiment: cut the IMAGE first, then run the CNN on every piece ("crop first"),
versus running the CNN once and cutting its feature map ("feature first", the 3x3 method so far).

Every piece / cell of a query is compared with every piece / cell of every database photo (cosine
similarity of D_all's 768-d feature); all pieces vote (no rejection: learn_threshold.py found tau ~ 0).
Choice of method is made on the 1080 own photos with leave-station-out (2.5 m); the 10 course samples
are evaluated once. Model D_all, database = dataset_all/train.csv. Nothing is trained or modified.
Images are first scaled to a 512-pixel long edge (the size of our dataset JPGs) before cutting.
Output: v1/crop_vote_out.txt
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe crop_vote.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import patch_vote_all as PA
import learn_threshold as LT

CROP_GRIDS = [(2, 2), (3, 3), (4, 3)]     # (rows, cols) of image pieces
FMAP_GRID = (3, 3)                        # feature-first reference
EXCL = 2.5


def crops(img, R, C):
    W, H = img.size
    return [img.crop((c * W // C, r * H // R, (c + 1) * W // C, (r + 1) * H // R)) for r in range(R) for c in range(C)]


def main():
    import importlib.util
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from PIL import Image, ImageOps

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = importlib.util.spec_from_file_location("dall_model", PA.MODEL_DIR / "model.py")
    mod = importlib.util.module_from_spec(spec); sys.modules["dall_model"] = mod; spec.loader.exec_module(mod)
    m = mod.Model(PA.MODEL_DIR / "model.pt").eval(); m.model.to(dev)
    bb, origin, S_M, tf = m.model.backbone, m.cfg["origin"], m.cfg["scale_m"], m.transform

    @torch.no_grad()
    def feats(tensors):
        out = []
        for i in range(0, len(tensors), 96):
            x = torch.stack(tensors[i:i + 96]).to(dev)
            out.append(F.normalize(bb.classifier(bb.avgpool(bb.features(x))), dim=1).cpu())
        return torch.cat(out).numpy().astype(np.float64)

    @torch.no_grad()
    def extract(paths):
        res = {"pos": [], "g": [], FMAP_GRID: [], **{("crop",) + g: [] for g in CROP_GRIDS}}
        pieces = {g: [] for g in CROP_GRIDS}
        for j, p in enumerate(paths):
            img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
            s = 512 / max(img.size)
            if s < 1:
                img = img.resize((round(img.width * s), round(img.height * s)), Image.BILINEAR)
            x = tf(img).unsqueeze(0).to(dev)
            f4 = bb.features(x); g = bb.classifier(bb.avgpool(f4))
            res["pos"].append((m.model.head(g).softmax(-1) @ m.model.centers * S_M).cpu()[0].numpy())
            res["g"].append(F.normalize(g, dim=1).cpu()[0].numpy())
            cell = F.adaptive_avg_pool2d(f4, FMAP_GRID).flatten(2).transpose(1, 2)
            res[FMAP_GRID].append(F.normalize(cell, dim=-1).cpu()[0].numpy())
            for gr in CROP_GRIDS:
                pieces[gr] += [tf(c) for c in crops(img, *gr)]
            print(f"  loaded {j + 1}/{len(paths)}", end="\r")
        print()
        for gr in CROP_GRIDS:
            print(f"  CNN on {len(pieces[gr])} pieces of grid {gr} ...")
            P = gr[0] * gr[1]
            res[("crop",) + gr] = feats(pieces[gr]).reshape(len(paths), P, -1)
        for k in ("pos", "g", FMAP_GRID):
            res[k] = np.array(res[k], dtype=np.float64)
        return res

    db_df = pd.read_csv(PA.DB_CSV); sa = pd.read_csv(PA.SAMP / "metadata.csv")
    xydb = PA.to_xy(db_df.Latitude, db_df.Longitude, origin); xyq = PA.to_xy(sa.Latitude, sa.Longitude, origin)
    print("database (1080)"); db = extract([PA.DB_CSV.parent / f for f in db_df.file_name])
    print("samples (10)"); q = extract([PA.SAMP / f for f in sa.file_name])

    configs = [("feature-first", FMAP_GRID)] + [("crop-first", ("crop",) + g) for g in CROP_GRIDS]
    D = np.linalg.norm(xydb[:, None] - xydb[None], axis=-1)
    rows = []
    for name, key in configs:
        R, C = key[-2], key[-1]
        for spatial in (False, True):
            mask = PA.neighbour_mask(R, C) if spatial else None
            for how in ("photo", "median"):
                lso = []
                for i in range(len(xydb)):
                    ok = D[i] > EXCL
                    b = PA.cell_best(db[key][i], db[key][ok], mask)
                    mg, n1 = LT.margins(b, xydb[ok])
                    lso.append(np.linalg.norm(LT.predict(b, mg, n1, np.ones(len(mg), bool), xydb[ok], how) - xydb[i]))
                te = []
                for i in range(len(xyq)):
                    b = PA.cell_best(q[key][i], db[key], mask)
                    mg, n1 = LT.margins(b, xydb)
                    te.append(np.linalg.norm(LT.predict(b, mg, n1, np.ones(len(mg), bool), xydb, how) - xyq[i]))
                rows.append((np.mean(lso), f"{name:13s} {R}x{C} {'spatial' if spatial else 'free   '} {how:6s}",
                             np.median(lso), np.array(te)))
                print("  done", rows[-1][1])

    lso_g = [np.linalg.norm(PA.knn(db["g"][i], db["g"][D[i] > EXCL], xydb[D[i] > EXCL]) - xydb[i]) for i in range(len(xydb))]
    te_g = np.array([np.linalg.norm(PA.knn(q["g"][i], db["g"], xydb) - xyq[i]) for i in range(len(xyq))])
    te_d = np.linalg.norm(q["pos"] - xyq, axis=1)

    lines = ["method                                   | 1080 own, leave-station-out | 10 course samples",
             "                                         |   mean    median            |   mean   median  >25m"]
    lines.append(f"{'D_all output (leaderboard version)':41s}|     -        -              | {te_d.mean():6.2f}  {np.median(te_d):6.2f}  {(te_d > 25).sum():3d}")
    lines.append(f"{'global kNN5 (whole image)':41s}| {np.mean(lso_g):6.2f}  {np.median(lso_g):6.2f}             | {te_g.mean():6.2f}  {np.median(te_g):6.2f}  {(te_g > 25).sum():3d}")
    for mean, tag, med, te in sorted(rows, key=lambda r: r[0]):
        lines.append(f"{tag:41s}| {mean:6.2f}  {med:6.2f}             | {te.mean():6.2f}  {np.median(te):6.2f}  {(te > 25).sum():3d}")
    best = min(rows, key=lambda r: r[0])
    lines.append(f"\nCHOSEN on own photos only: {best[1].strip()}")
    lines.append("per-sample error (m): D_all output | chosen")
    for i, fn in enumerate(sa.file_name):
        lines.append(f"{fn:14s} {te_d[i]:7.1f}  {best[3][i]:7.1f}")
    lines.append("\nCaveats: D_all has seen the 1080 photos (leave-station-out numbers are optimistic);"
                 " only 10 test images, 8 from one spot.")
    out = "\n".join(lines); print(out)
    (HERE / "crop_vote_out.txt").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
