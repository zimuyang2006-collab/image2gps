"""Learn the cell-rejection threshold from the training photos, then test once on the 10 course samples.

Only the RANGE of the threshold is fixed by hand (TAU_LO..TAU_HI). The value inside the range, the grid,
spatial on/off and the voting rule are chosen on the 1080 own photos with leave-station-out:
every photo is a query, all photos within EXCL m of it (its own shooting station) are removed from the
database, and the error of the remaining match is measured. The 10 course samples are NOT used for any
choice; they are evaluated once at the end.

Cell rule: margin = s1 - s2 (s1 best cosine similarity of the cell, s2 best among photos > SEP m away from
the best photo). A cell votes only if margin >= tau (at least MIN_KEEP cells always vote).
Model D_all (runs/D_all), database = dataset_all/train.csv (1080 photos). Nothing is trained or modified.
Output: v1/learn_threshold_out.txt
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe learn_threshold.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import patch_vote_all as PA   # same features and helpers; its main() is not run

TAU_LO, TAU_HI, TAU_STEPS = 0.0, 0.15, 31      # hand-set range of the margin threshold
EXCL = 2.5                                     # leave-station-out radius (m)
MIN_KEEP = 2
GRIDS = [(3, 3), (4, 4), (4, 3)]


# ---------------- numpy-only helpers ----------------
def margins(best, xydb, sep=PA.SEP):
    n1 = best.argmax(1); s1 = best.max(1)
    far = np.linalg.norm(xydb[None] - xydb[n1][:, None], axis=-1) > sep
    return s1 - np.where(far, best, -np.inf).max(1), n1


def keep_by_tau(mg, tau, min_keep=MIN_KEEP):
    keep = mg >= tau
    if keep.sum() < min_keep:
        keep = np.zeros(len(mg), bool); keep[np.argsort(-mg)[:min_keep]] = True
    return keep


def predict(best, mg, n1, keep, xydb, how):
    if how == "photo":
        return PA.vote_photo(best, keep, xydb)
    return PA.vote_median(mg, keep, n1, xydb)
# ---------------- end helpers ----------------


def main():
    import importlib.util
    import pandas as pd
    import torch
    import torch.nn.functional as F

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = importlib.util.spec_from_file_location("dall_model", PA.MODEL_DIR / "model.py")
    mod = importlib.util.module_from_spec(spec); sys.modules["dall_model"] = mod; spec.loader.exec_module(mod)
    m = mod.Model(PA.MODEL_DIR / "model.pt").eval(); m.model.to(dev)
    bb, origin, S_M = m.model.backbone, m.cfg["origin"], m.cfg["scale_m"]

    @torch.no_grad()
    def extract(paths, bs=32):
        out = {"pos": [], **{g: [] for g in GRIDS}}
        for i in range(0, len(paths), bs):
            x = torch.stack([m._prepare(p) for p in paths[i:i + bs]]).float().to(dev)
            f4 = bb.features(x)
            g = bb.classifier(bb.avgpool(f4))
            out["pos"].append((m.model.head(g).softmax(-1) @ m.model.centers * S_M).cpu())
            for (R, C) in GRIDS:
                p = F.adaptive_avg_pool2d(f4, (R, C)).flatten(2).transpose(1, 2)
                out[(R, C)].append(F.normalize(p, dim=-1).cpu())
            print(f"  {min(i + bs, len(paths))}/{len(paths)}", end="\r")
        print()
        return {k: torch.cat(v).numpy().astype(np.float64) for k, v in out.items()}

    db_df = pd.read_csv(PA.DB_CSV); sa = pd.read_csv(PA.SAMP / "metadata.csv")
    xydb = PA.to_xy(db_df.Latitude, db_df.Longitude, origin)
    xyq = PA.to_xy(sa.Latitude, sa.Longitude, origin)
    print("extracting database (1080)"); db = extract([PA.DB_CSV.parent / f for f in db_df.file_name])
    print("extracting samples (10)"); q = extract([PA.SAMP / f for f in sa.file_name])

    taus = np.linspace(TAU_LO, TAU_HI, TAU_STEPS)
    D = np.linalg.norm(xydb[:, None] - xydb[None], axis=-1)          # [N,N] distances between own photos
    lines = [f"Threshold range [{TAU_LO}, {TAU_HI}], {TAU_STEPS} steps; leave-station-out radius {EXCL} m; "
             f"min {MIN_KEEP} cells vote.\n", "=== LEARNING on 1080 own photos (leave-station-out) ==="]
    table = []   # (mean_err, grid, spatial, how, tau, median_err, kept)
    all_margins = []
    for (R, C) in GRIDS:
        for spatial in (False, True):
            mask = PA.neighbour_mask(R, C) if spatial else None
            print(f"learning {R}x{C} spatial={spatial} ...")
            per_q = []
            for i in range(len(xydb)):
                ok = D[i] > EXCL
                b = PA.cell_best(db[(R, C)][i], db[(R, C)][ok], mask)
                mg, n1 = margins(b, xydb[ok]); all_margins.append(mg)
                per_q.append((b, mg, n1, xydb[ok]))
            for how in ("photo", "median"):
                errs = np.zeros((len(taus), len(per_q))); kept = np.zeros(len(taus))
                for i, (b, mg, n1, xyok) in enumerate(per_q):
                    for t, tau in enumerate(taus):
                        k = keep_by_tau(mg, tau)
                        errs[t, i] = np.linalg.norm(predict(b, mg, n1, k, xyok, how) - xydb[i])
                        kept[t] += k.mean() / len(per_q)
                mean = errs.mean(1); bt = int(np.argmin(mean))
                edge = "  <- at range edge, widen range" if bt in (0, len(taus) - 1) and TAU_STEPS > 1 else ""
                table.append((mean[bt], (R, C), spatial, how, taus[bt], np.median(errs[bt]), kept[bt], mean[0]))
                lines.append(f"{R}x{C} {'spatial' if spatial else 'free   '} {how:6s}  learned tau {taus[bt]:.4f}  "
                             f"mean {mean[bt]:6.2f} m (tau=0: {mean[0]:6.2f})  median {np.median(errs[bt]):5.2f}  "
                             f"cells kept {kept[bt]:.2f}{edge}")
    mg_all = np.concatenate(all_margins)
    lines.append("margin distribution (all cells): " +
                 "  ".join(f"p{p}={np.percentile(mg_all, p):.4f}" for p in (5, 25, 50, 75, 95)))

    best = min(table, key=lambda r: r[0])
    _, (R, C), spatial, how, tau, *_ = best
    lines.append(f"\nCHOSEN on training photos only: {R}x{C} {'spatial' if spatial else 'free'} {how}, tau = {tau:.4f}")

    # ---- one-time test on the 10 course samples ----
    mask = PA.neighbour_mask(R, C) if spatial else None
    rows, errs_m, errs_0 = [], [], []
    for i in range(len(xyq)):
        b = PA.cell_best(q[(R, C)][i], db[(R, C)], mask)
        mg, n1 = margins(b, xydb)
        k = keep_by_tau(mg, tau)
        e = np.linalg.norm(predict(b, mg, n1, k, xydb, how) - xyq[i])
        e0 = np.linalg.norm(predict(b, mg, n1, np.ones(len(mg), bool), xydb, how) - xyq[i])
        ed = np.linalg.norm(q["pos"][i] - xyq[i])
        errs_m.append(e); errs_0.append(e0)
        rows.append(f"{sa.file_name[i]:14s} D_all output {ed:7.1f}   cells all {e0:7.1f}   learned tau {e:7.1f}   "
                    f"cells kept {k.sum()}/{len(k)}")
    ed_all = np.linalg.norm(q["pos"] - xyq, axis=1)
    lines.append("\n=== TEST on 10 course samples (used once, after all choices) ===")
    lines.append(f"D_all output (leaderboard version): mean {ed_all.mean():6.2f}  median {np.median(ed_all):6.2f}")
    lines.append(f"chosen config, all cells vote     : mean {np.mean(errs_0):6.2f}  median {np.median(errs_0):6.2f}")
    lines.append(f"chosen config, learned tau        : mean {np.mean(errs_m):6.2f}  median {np.median(errs_m):6.2f}")
    lines += rows
    lines.append("\nCaveats: D_all has seen the 1080 photos in training (learning set is optimistic, no season change);"
                 " only 10 test images, 8 from one spot.")
    out = "\n".join(lines); print(out)
    (HERE / "learn_threshold_out.txt").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
