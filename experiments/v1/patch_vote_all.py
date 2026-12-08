"""Read-only experiment on the FINAL setting: model D_all (trained on all 1080 own photos),
database = the same 1080 photos, evaluation = only the 10 course sample photos (never trained on).

The CNN feature map (stage4, 7x7) is cut into a grid of cells (3x3, 4x4, 4 rows x 3 cols).
Each query cell is compared with EVERY cell of every database photo (cosine similarity),
optionally only with cells at a neighbouring grid position ("spatial").
Cell selection (which cells may vote):
  all          every cell votes
  ratio top%   Lowe-style test: margin = s1 - s2, s1 = best similarity, s2 = best similarity among photos
               more than 25 m from the best photo; keep the cells with the largest margins
  z top50%     z = (s_max - mean) / std over all photos (older test, kept for comparison)
Two ways to turn kept cells into a position:
  photo   kept cells score every photo, top-5 photos averaged
  median  every kept cell votes for its own best photo's position; weighted geometric median
Nothing is trained or modified. Output: v1/patch_vote_all_out.txt, v1/patch_vis_all/<sample>.jpg
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe patch_vote_all.py
"""
import importlib.util, math, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODEL_DIR = HERE / "runs" / "D_all"
DB_CSV = ROOT / "dataset_all" / "train.csv"          # 1080 own photos, paths relative to dataset_all/
SAMP = ROOT / "5190 final template" / "train"
R_EARTH, T, KTOP, SEP = 6371000.0, 0.05, 5, 25.0
GRIDS = [(3, 3), (4, 4), (4, 3)]                     # (rows, cols)
RULES = ["all", "ratio top75%", "ratio top50%", "ratio top33%", "z top50%"]


# ---------------- numpy-only helpers ----------------
def to_xy(lat, lon, origin):
    lat0, lon0 = origin
    return np.stack([R_EARTH * np.radians(np.asarray(lon) - lon0) * math.cos(math.radians(lat0)),
                     R_EARTH * np.radians(np.asarray(lat) - lat0)], -1)


def neighbour_mask(R, C):
    r, c = np.divmod(np.arange(R * C), C)
    return (np.abs(r[:, None] - r[None]) <= 1) & (np.abs(c[:, None] - c[None]) <= 1)


def cell_best(q, db, mask=None):
    """q [P,C], db [N,P,C] -> best[p,n] = most similar cell of photo n to query cell p."""
    N, P, Cd = db.shape
    s = (q @ db.reshape(-1, Cd).T).reshape(P, N, P)
    if mask is not None:
        s = np.where(mask[:, None, :], s, -np.inf)
    return s.max(-1)


def select(best, xydb, rule, sep=SEP):
    n1 = best.argmax(1); s1 = best.max(1)
    if rule.startswith("z"):
        score = (s1 - best.mean(1)) / (best.std(1) + 1e-8)
    else:
        far = np.linalg.norm(xydb[None] - xydb[n1][:, None], axis=-1) > sep
        score = s1 - np.where(far, best, -np.inf).max(1)            # ratio-test margin
    P = len(score)
    if rule == "all":
        keep = np.ones(P, bool)
    else:
        frac = float(rule.split("top")[1][:-1]) / 100
        keep = np.zeros(P, bool); keep[np.argsort(-score)[:max(1, int(round(frac * P)))]] = True
    return keep, score, n1


def vote_photo(best, keep, xydb, k=KTOP):
    S = best[keep].mean(0); idx = np.argsort(-S)[:k]
    w = np.exp((S[idx] - S[idx].max()) / T)
    return (w / w.sum()) @ xydb[idx]


def geo_median(pts, w, iters=50):
    w = np.maximum(w, 1e-6); x = (w @ pts) / w.sum()
    for _ in range(iters):
        a = w / np.maximum(np.linalg.norm(pts - x, axis=1), 1e-3)
        x = (a @ pts) / a.sum()
    return x


def vote_median(score, keep, n1, xydb):
    w = np.maximum(score[keep], 0) + 1e-3
    return geo_median(xydb[n1[keep]], w)


def knn(fq, fdb, xydb, k=KTOP):
    s = fdb @ fq; idx = np.argsort(-s)[:k]
    w = np.exp((s[idx] - s[idx].max()) / T)
    return (w / w.sum()) @ xydb[idx]
# ---------------- end helpers ----------------


def main():
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from PIL import Image, ImageOps, ImageDraw

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = importlib.util.spec_from_file_location("dall_model", MODEL_DIR / "model.py")
    mod = importlib.util.module_from_spec(spec); sys.modules["dall_model"] = mod; spec.loader.exec_module(mod)
    m = mod.Model(MODEL_DIR / "model.pt").eval(); m.model.to(dev)
    bb, origin, S_M = m.model.backbone, m.cfg["origin"], m.cfg["scale_m"]

    @torch.no_grad()
    def extract(paths, bs=32):
        out = {"g": [], "pos": [], **{g: [] for g in GRIDS}}
        for i in range(0, len(paths), bs):
            x = torch.stack([m._prepare(p) for p in paths[i:i + bs]]).float().to(dev)
            f4 = bb.features(x)
            g = bb.classifier(bb.avgpool(f4))
            pos = m.model.head(g).softmax(-1) @ m.model.centers                 # D_all's own output
            out["g"].append(F.normalize(g, dim=1).cpu()); out["pos"].append((pos * S_M).cpu())
            for (R, C) in GRIDS:
                p = F.adaptive_avg_pool2d(f4, (R, C)).flatten(2).transpose(1, 2)
                out[(R, C)].append(F.normalize(p, dim=-1).cpu())
            print(f"  {min(i + bs, len(paths))}/{len(paths)}", end="\r")
        print()
        return {k: torch.cat(v).numpy().astype(np.float64) for k, v in out.items()}

    db_df = pd.read_csv(DB_CSV); sa = pd.read_csv(SAMP / "metadata.csv")
    dbpaths = [DB_CSV.parent / f for f in db_df.file_name]
    xydb = to_xy(db_df.Latitude, db_df.Longitude, origin)
    qpaths = [SAMP / f for f in sa.file_name]; xy = to_xy(sa.Latitude, sa.Longitude, origin)
    print("extracting database (1080)"); db = extract(dbpaths)
    print("extracting samples (10)"); q = extract(qpaths)

    res = {"D_all output (leaderboard version)": q["pos"],
           "global kNN5": np.array([knn(q["g"][i], db["g"], xydb) for i in range(len(xy))])}
    kept, vis = {}, {}
    for (R, C) in GRIDS:
        for spatial in (False, True):
            mask = neighbour_mask(R, C) if spatial else None
            bests = [cell_best(q[(R, C)][i], db[(R, C)], mask) for i in range(len(xy))]
            for rule in RULES:
                tag = f"{R}x{C} {'spatial' if spatial else 'free   '} {rule:12s}"
                pp, pm, fr = [], [], []
                for i, b in enumerate(bests):
                    keep, sc, n1 = select(b, xydb, rule)
                    pp.append(vote_photo(b, keep, xydb)); pm.append(vote_median(sc, keep, n1, xydb)); fr.append(keep.mean())
                    if (R, C) == (4, 3) and not spatial and rule == "ratio top50%":
                        vis[i] = (keep, sc, n1, np.linalg.norm(pm[-1] - xy[i]))
                res[tag + " photo"] = np.array(pp); res[tag + " median"] = np.array(pm)
                kept[tag + " photo"] = kept[tag + " median"] = np.mean(fr)

    lines = ["=== 10 course samples, model D_all, database 1080 own photos: error (m) ==="]
    for k, pred in res.items():
        e = np.linalg.norm(pred - xy, axis=1)
        lines.append(f"{k:44s} mean {e.mean():6.2f}  median {np.median(e):6.2f}  max {e.max():6.1f}  >25m: {(e > 25).sum():2d}"
                     + (f"  kept {kept[k]:.2f}" if k in kept else ""))
    best_k = min((k for k in res if k in kept), key=lambda k: np.linalg.norm(res[k] - xy, axis=1).mean())
    cols = ["D_all output (leaderboard version)", "global kNN5", "4x3 free    ratio top50% median", best_k]
    lines.append("\nper-sample error (m):  " + " | ".join(c.strip() for c in cols))
    for i, fn in enumerate(sa.file_name):
        lines.append(f"{fn:14s} " + "  ".join(f"{np.linalg.norm(res[c][i] - xy[i]):7.1f}" for c in cols))
    lines.append("\nNote: only 10 images and 8 of them are from one spot, so differences of a few metres are noise.")
    out = "\n".join(lines); print(out)
    (HERE / "patch_vote_all_out.txt").write_text(out + "\n", encoding="utf-8")

    vd = HERE / "patch_vis_all"; vd.mkdir(exist_ok=True)
    R, C, W, H = 4, 3, 252, 336
    for i, (keep, sc, n1, err) in vis.items():
        qi = ImageOps.exif_transpose(Image.open(qpaths[i])).convert("RGB").resize((W, H))
        canvas = Image.new("RGB", (W, H + 24), "white"); canvas.paste(qi, (0, 24))
        d = ImageDraw.Draw(canvas, "RGBA"); cw, ch = W // C, H // R
        for p in range(R * C):
            r, c = divmod(p, C)
            box = (c * cw, 24 + r * ch, (c + 1) * cw - 1, 24 + (r + 1) * ch - 1)
            d.rectangle(box, fill=(0, 200, 0, 70) if keep[p] else (220, 0, 0, 110), outline=(255, 255, 255, 255))
            d.text((box[0] + 4, box[1] + 4), f"{sc[p]:.3f}", fill=(255, 255, 255, 255))
        d.text((4, 4), f"{sa.file_name[i]} err {err:.1f} m (4x3 ratio top50% median)", fill="black")
        canvas.save(vd / f"{Path(sa.file_name[i]).stem}.jpg", quality=88)
    print("pictures saved in", vd)


if __name__ == "__main__":
    main()
