"""Read-only experiment: patch voting.

Each image goes through the CNN once; its feature map is split into a G x G grid of patches.
Every patch is matched on its own against all patches of every train photo. A patch whose best
match does not stand out from its average match (low z-score) is treated as "novel" (new building,
trailer, foliage...) and ignored. The remaining patches vote for the most similar train photos, and
the top-k photos' GPS positions are averaged.

Model: D (submission/, trained on dataset/train.csv only), so val (241) and the 10 course samples
are unseen. Nothing is trained or modified.
Output: v1/patch_vote_out.txt and v1/patch_vis/<sample>.jpg (green = kept patch, red = ignored)

Usage (from v1, venv active):  ..\\.venv5190\\Scripts\\python.exe patch_vote.py
"""
import importlib.util, math, sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SUB, DS, SAMP = ROOT / "submission", ROOT / "dataset", ROOT / "5190 final template" / "train"
R_EARTH, T, KTOP = 6371000.0, 0.05, 5
GRIDS = [("s4", 3), ("s4", 4), ("s3", 4)]          # (CNN stage, grid size)
SELECT = ["all", "top75%", "top50%", "z>4", "z>5"]   # which patches are allowed to vote


# ---------------- numpy-only helpers ----------------
def to_xy(lat, lon, origin):
    lat0, lon0 = origin
    x = R_EARTH * np.radians(np.asarray(lon) - lon0) * math.cos(math.radians(lat0))
    y = R_EARTH * np.radians(np.asarray(lat) - lat0)
    return np.stack([x, y], -1)


def neighbour_mask(G):
    r, c = np.divmod(np.arange(G * G), G)
    return (np.abs(r[:, None] - r[None]) <= 1) & (np.abs(c[:, None] - c[None]) <= 1)  # [P,P]


def patch_best(q, db, mask=None):
    """q [P,C], db [N,P,C] (L2-normalised). Returns best[p,n] = max over db patches p' of q[p].db[n,p']."""
    N, P, C = db.shape
    s = (q @ db.reshape(-1, C).T).reshape(P, N, P)
    if mask is not None:
        s = np.where(mask[:, None, :], s, -np.inf)
    return s.max(-1)


def select_patches(best, rule):
    """best [P,N] -> bool keep [P] and z [P]."""
    z = (best.max(1) - best.mean(1)) / (best.std(1) + 1e-8)
    P = len(z)
    if rule == "all":
        keep = np.ones(P, bool)
    elif rule.startswith("top"):
        frac = float(rule[3:-1]) / 100
        keep = np.zeros(P, bool); keep[np.argsort(-z)[:max(1, int(round(frac * P)))]] = True
    else:
        keep = z > float(rule[2:])
    if not keep.any():
        keep[np.argmax(z)] = True                     # never discard every patch
    return keep, z


def vote(best, keep, xydb, k=KTOP):
    S = best[keep].mean(0)                            # [N] average similarity of the kept patches
    idx = np.argsort(-S)[:k]
    w = np.exp((S[idx] - S[idx].max()) / T)
    return (w / w.sum()) @ xydb[idx], idx[0]


def knn(fq, fdb, xydb, k=KTOP):
    s = fq @ fdb
    idx = np.argsort(-s)[:k]
    w = np.exp((s[idx] - s[idx].max()) / T)
    return (w / w.sum()) @ xydb[idx]
# ---------------- end helpers ----------------


def main():
    import torch
    import torch.nn.functional as F
    from PIL import Image, ImageOps, ImageDraw

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = importlib.util.spec_from_file_location("sub_model", SUB / "model.py")
    mod = importlib.util.module_from_spec(spec); sys.modules["sub_model"] = mod; spec.loader.exec_module(mod)
    m = mod.Model(SUB / "model.pt").eval(); m.model.to(dev)
    bb = m.model.backbone
    origin = m.cfg["origin"]

    @torch.no_grad()
    def extract(paths, bs=32):
        out = {"g": [], **{f"{l}{G}": [] for l, G in GRIDS}}
        for i in range(0, len(paths), bs):
            x = torch.stack([m._prepare(p) for p in paths[i:i + bs]]).float().to(dev)
            f3 = bb.features[:6](x)                    # [B,384,14,14]
            f4 = bb.features[6:](f3)                   # [B,768,7,7]
            g = bb.classifier(bb.avgpool(f4))          # global feature used by D's head
            out["g"].append(F.normalize(g, dim=1).cpu())
            for l, G in GRIDS:
                f = f3 if l == "s3" else f4
                p = F.adaptive_avg_pool2d(f, G).flatten(2).transpose(1, 2)   # [B,G*G,C]
                out[f"{l}{G}"].append(F.normalize(p, dim=-1).cpu())
            print(f"  {min(i + bs, len(paths))}/{len(paths)}", end="\r")
        print()
        return {k: torch.cat(v).numpy().astype(np.float32) for k, v in out.items()}

    tr, va, sa = pd.read_csv(DS / "train.csv"), pd.read_csv(DS / "val.csv"), pd.read_csv(SAMP / "metadata.csv")
    sets = {"train": ([DS / f for f in tr.file_name], to_xy(tr.Latitude, tr.Longitude, origin)),
            "val(241)": ([DS / f for f in va.file_name], to_xy(va.Latitude, va.Longitude, origin)),
            "samples(10)": ([SAMP / f for f in sa.file_name], to_xy(sa.Latitude, sa.Longitude, origin))}
    F_ = {}
    for name, (paths, _) in sets.items():
        print("extracting", name); F_[name] = extract(paths)
    db, xydb, dbpaths = F_["train"], sets["train"][1], sets["train"][0]

    lines, zall = [], []
    vis = {}
    for qname in ["val(241)", "samples(10)"]:
        q, xy = F_[qname], sets[qname][1]
        res = {"global_knn5": np.array([knn(q["g"][i], db["g"].T, xydb) for i in range(len(xy))])}
        kept = {}
        for l, G in GRIDS:
            key = f"{l}{G}"
            for spatial in (False, True):
                mask = neighbour_mask(G) if spatial else None
                bests = [patch_best(q[key][i], db[key], mask) for i in range(len(xy))]
                for rule in SELECT:
                    name = f"{l} {G}x{G} {'spatial' if spatial else 'free   '} {rule}"
                    preds, fr = [], []
                    for i, b in enumerate(bests):
                        keep, z = select_patches(b, rule)
                        pos, top1 = vote(b, keep, xydb)
                        preds.append(pos); fr.append(keep.mean())
                        if rule == "all" and spatial and key == "s4" + "4":
                            zall.append(z)
                        if qname == "samples(10)" and key == "s44" and spatial and rule == "top50%":
                            vis[i] = (keep, z, top1, np.linalg.norm(pos - xy[i]))
                    res[name] = np.array(preds); kept[name] = np.mean(fr)
        lines.append(f"\n=== {qname}: error (m)   [kept = average share of patches that vote] ===")
        for k, pred in res.items():
            e = np.linalg.norm(pred - xy, axis=1)
            lines.append(f"{k:32s} mean {e.mean():6.2f}  median {np.median(e):6.2f}  max {e.max():6.1f}"
                         + (f"  kept {kept[k]:.2f}" if k in kept else ""))
        if qname == "samples(10)":
            lines.append("\nper-sample error (m): global_knn5 | s4 4x4 spatial all | s4 4x4 spatial top50%")
            for i, fn in enumerate(sa.file_name):
                row = [np.linalg.norm(res[k][i] - xy[i]) for k in
                       ("global_knn5", "s4 4x4 spatial all", "s4 4x4 spatial top50%")]
                lines.append(f"{fn:14s} " + "  ".join(f"{v:6.1f}" for v in row))
    z = np.concatenate(zall)
    lines.append("\nz-score distribution of patches (s4 4x4 spatial, val+samples): "
                 + "  ".join(f"p{p}={np.percentile(z, p):.2f}" for p in (5, 25, 50, 75, 95)))
    out = "\n".join(lines); print(out)
    (HERE / "patch_vote_out.txt").write_text(out + "\n", encoding="utf-8")

    # pictures for the 10 samples: query with grid (green kept / red ignored, z value) + best train photo
    vd = HERE / "patch_vis"; vd.mkdir(exist_ok=True)
    G, S = 4, 336
    for i, (keep, zz, top1, err) in vis.items():
        qi = ImageOps.exif_transpose(Image.open(sets["samples(10)"][0][i])).convert("RGB").resize((S, S))
        di = ImageOps.exif_transpose(Image.open(dbpaths[top1])).convert("RGB").resize((S, S))
        canvas = Image.new("RGB", (2 * S + 10, S + 24), "white")
        canvas.paste(qi, (0, 24)); canvas.paste(di, (S + 10, 24))
        d = ImageDraw.Draw(canvas, "RGBA"); c = S // G
        for p in range(G * G):
            r, cc = divmod(p, G)
            box = (cc * c, 24 + r * c, (cc + 1) * c - 1, 24 + (r + 1) * c - 1)
            col = (0, 200, 0, 70) if keep[p] else (220, 0, 0, 110)
            d.rectangle(box, fill=col, outline=(255, 255, 255, 255))
            d.text((box[0] + 4, box[1] + 4), f"{zz[p]:.1f}", fill=(255, 255, 255, 255))
        d.text((4, 4), f"{sa.file_name[i]}  err {err:.1f} m  (green=kept, red=ignored, number=z)", fill="black")
        d.text((S + 14, 4), f"best train match: {Path(dbpaths[top1]).name}", fill="black")
        canvas.save(vd / f"{Path(sa.file_name[i]).stem}.jpg", quality=88)
    print("pictures saved in", vd)


if __name__ == "__main__":
    main()
