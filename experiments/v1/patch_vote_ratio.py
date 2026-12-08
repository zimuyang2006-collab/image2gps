"""Read-only experiment: patch voting with a Lowe-style ratio test and robust (geometric-median) voting.

Same features as patch_vote.py (model D from submission/, trained on train.csv only; queries = val 241
and the 10 course samples, both unseen). For every patch:
  s1 = best similarity over all train photos (photo n1)
  s2 = best similarity over train photos more than SEP metres away from n1
  margin = s1 - s2   (large = the patch points to ONE place; small = it looks like several places)
Patches with small margin are ignored (trailer, foliage, generic walls...).
Two ways to turn the kept patches into a position:
  A "photo"  : kept patches score every train photo (as in patch_vote.py), top-5 photos averaged
  B "median" : every kept patch votes for the position of ITS best photo; weighted geometric median
               of those votes (a few wrong patches cannot pull the answer away)
Nothing is trained or modified. Output: v1/patch_vote_ratio_out.txt, v1/patch_vis_ratio/<sample>.jpg
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe patch_vote_ratio.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import patch_vote as PV   # reuse helpers; its main() is not run

SEP = 25.0
GRIDS = [("s4", 3), ("s4", 4)]
RULES = ["all", "top75%", "top50%", "top33%"]


# ---------------- numpy-only helpers ----------------
def ratio_select(best, xydb, rule, sep=SEP):
    """best [P,N] -> keep [P] bool, margin [P], n1 [P] (best photo per patch)."""
    n1 = best.argmax(1)
    s1 = best.max(1)
    far = np.linalg.norm(xydb[None, :, :] - xydb[n1][:, None, :], axis=-1) > sep   # [P,N]
    s2 = np.where(far, best, -np.inf).max(1)
    margin = s1 - s2
    P = len(margin)
    if rule == "all":
        keep = np.ones(P, bool)
    else:
        frac = float(rule[3:-1]) / 100
        keep = np.zeros(P, bool); keep[np.argsort(-margin)[:max(1, int(round(frac * P)))]] = True
    return keep, margin, n1


def geo_median(pts, w, iters=50):
    """Weighted geometric median (Weiszfeld). pts [M,2], w [M] >= 0."""
    w = np.maximum(w, 1e-6)
    x = (w @ pts) / w.sum()
    for _ in range(iters):
        d = np.maximum(np.linalg.norm(pts - x, axis=1), 1e-3)
        a = w / d
        x = (a @ pts) / a.sum()
    return x


def median_vote(margin, keep, n1, xydb):
    w = np.maximum(margin[keep], 0) + 1e-3
    return geo_median(xydb[n1[keep]], w)
# ---------------- end helpers ----------------


def main():
    import importlib.util
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from PIL import Image, ImageOps, ImageDraw

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = importlib.util.spec_from_file_location("sub_model", PV.SUB / "model.py")
    mod = importlib.util.module_from_spec(spec); sys.modules["sub_model"] = mod; spec.loader.exec_module(mod)
    m = mod.Model(PV.SUB / "model.pt").eval(); m.model.to(dev)
    bb, origin = m.model.backbone, m.cfg["origin"]

    @torch.no_grad()
    def extract(paths, bs=32):
        out = {"g": [], **{f"{l}{G}": [] for l, G in GRIDS}}
        for i in range(0, len(paths), bs):
            x = torch.stack([m._prepare(p) for p in paths[i:i + bs]]).float().to(dev)
            f4 = bb.features(x)                                     # [B,768,7,7]
            out["g"].append(F.normalize(bb.classifier(bb.avgpool(f4)), dim=1).cpu())
            for l, G in GRIDS:
                p = F.adaptive_avg_pool2d(f4, G).flatten(2).transpose(1, 2)
                out[f"{l}{G}"].append(F.normalize(p, dim=-1).cpu())
            print(f"  {min(i + bs, len(paths))}/{len(paths)}", end="\r")
        print()
        return {k: torch.cat(v).numpy().astype(np.float32) for k, v in out.items()}

    tr = pd.read_csv(PV.DS / "train.csv"); va = pd.read_csv(PV.DS / "val.csv"); sa = pd.read_csv(PV.SAMP / "metadata.csv")
    sets = {"train": ([PV.DS / f for f in tr.file_name], PV.to_xy(tr.Latitude, tr.Longitude, origin)),
            "val(241)": ([PV.DS / f for f in va.file_name], PV.to_xy(va.Latitude, va.Longitude, origin)),
            "samples(10)": ([PV.SAMP / f for f in sa.file_name], PV.to_xy(sa.Latitude, sa.Longitude, origin))}
    Fe = {}
    for k, (paths, _) in sets.items():
        print("extracting", k); Fe[k] = extract(paths)
    db, xydb, dbpaths = Fe["train"], sets["train"][1], sets["train"][0]

    lines, vis = [], {}
    for qn in ["val(241)", "samples(10)"]:
        q, xy = Fe[qn], sets[qn][1]
        res = {"global_knn5": np.array([PV.knn(q["g"][i], db["g"].T, xydb) for i in range(len(xy))])}
        kept = {}
        for l, G in GRIDS:
            key = f"{l}{G}"
            for spatial in (False, True):
                mask = PV.neighbour_mask(G) if spatial else None
                bests = [PV.patch_best(q[key][i], db[key], mask) for i in range(len(xy))]
                for rule in RULES:
                    tag = f"{l} {G}x{G} {'spatial' if spatial else 'free   '} {rule:6s}"
                    pa, pb, fr = [], [], []
                    for i, b in enumerate(bests):
                        keep, mg, n1 = ratio_select(b, xydb, rule)
                        pa.append(PV.vote(b, keep, xydb)[0])
                        pb.append(median_vote(mg, keep, n1, xydb))
                        fr.append(keep.mean())
                        if qn == "samples(10)" and key == "s44" and not spatial and rule == "top50%":
                            vis[i] = (keep, mg, n1, np.linalg.norm(pb[-1] - xy[i]))
                    res[tag + " A photo"] = np.array(pa); res[tag + " B median"] = np.array(pb)
                    kept[tag + " A photo"] = kept[tag + " B median"] = np.mean(fr)
        lines.append(f"\n=== {qn}: error (m)  [kept = share of patches that vote; ratio test sep {SEP:.0f} m] ===")
        for k, pred in res.items():
            e = np.linalg.norm(pred - xy, axis=1)
            lines.append(f"{k:42s} mean {e.mean():6.2f}  median {np.median(e):6.2f}  max {e.max():6.1f}"
                         f"  >50m: {(e > 50).sum():3d}" + (f"  kept {kept[k]:.2f}" if k in kept else ""))
        if qn == "samples(10)":
            cols = ["global_knn5", "s4 4x4 free    all    A photo", "s4 4x4 free    top50% B median",
                    "s4 3x3 free    top50% B median"]
            lines.append("\nper-sample error (m): " + " | ".join(c.strip() for c in cols))
            for i, fn in enumerate(sa.file_name):
                lines.append(f"{fn:14s} " + "  ".join(f"{np.linalg.norm(res[c][i] - xy[i]):6.1f}" for c in cols))
    out = "\n".join(lines); print(out)
    (HERE / "patch_vote_ratio_out.txt").write_text(out + "\n", encoding="utf-8")

    vd = HERE / "patch_vis_ratio"; vd.mkdir(exist_ok=True)
    G, S = 4, 336
    for i, (keep, mg, n1, err) in vis.items():
        qi = ImageOps.exif_transpose(Image.open(sets["samples(10)"][0][i])).convert("RGB").resize((S, S))
        canvas = Image.new("RGB", (S, S + 24), "white"); canvas.paste(qi, (0, 24))
        d = ImageDraw.Draw(canvas, "RGBA"); c = S // G
        for p in range(G * G):
            r, cc = divmod(p, G)
            box = (cc * c, 24 + r * c, (cc + 1) * c - 1, 24 + (r + 1) * c - 1)
            d.rectangle(box, fill=(0, 200, 0, 70) if keep[p] else (220, 0, 0, 110), outline=(255, 255, 255, 255))
            d.text((box[0] + 4, box[1] + 4), f"{mg[p]:.3f}", fill=(255, 255, 255, 255))
        d.text((4, 4), f"{sa.file_name[i]}  err {err:.1f} m  (ratio test top50%, B median)", fill="black")
        canvas.save(vd / f"{Path(sa.file_name[i]).stem}.jpg", quality=88)
    print("pictures saved in", vd)


if __name__ == "__main__":
    main()
