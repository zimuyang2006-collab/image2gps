"""Does adding the re-shot photos help?  (results -> report_materials/results/eval_v7.txt)
  0. consistency: build_v7.new_feats() on 16 old photos vs the rows stored in C (cosine)
  1. C as uploaded (old 1080-photo database) on the 197 new photos (another day = the leaderboard situation)
  2. split the 59 new groups in two halves (seed 0); query one half with C + the other half in the database, K 7 and 10;
     compared with 1. on the same photos
  3. submission_v7 on the 10 course samples (+ time)
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe eval_v7.py
"""
import sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import build_v7 as B   # noqa: E402

OUT = ROOT / "report_materials" / "results" / "eval_v7.txt"
LOG = []


def log(s=""):
    print(s, flush=True); LOG.append(s); OUT.write_text("\n".join(LOG) + "\n", encoding="utf-8")


def hav(a, b):
    a, b = np.radians(np.asarray(a, float)), np.radians(np.asarray(b, float))
    h = np.sin((b[:, 0] - a[:, 0]) / 2) ** 2 + np.cos(a[:, 0]) * np.cos(b[:, 0]) * np.sin((b[:, 1] - a[:, 1]) / 2) ** 2
    return 2 * 6371000.0 * np.arcsin(np.sqrt(h))


def run(m, paths, truth):
    t = time.time(); p = []
    for i in range(0, len(paths), 16):
        p += m.predict(paths[i:i + 16])
    return hav(truth, p), time.time() - t


def stats(e):
    return f"mean {e.mean():6.2f} m | median {np.median(e):5.2f} | <10 m {np.mean(e < 10) * 100:4.0f}% | >25 m {int((e > 25).sum())}"


def main():
    base = B.DB2.parent
    db = pd.read_csv(B.DB2); ph = pd.read_csv(base / "photos.csv")
    old_n = len(pd.read_csv(ROOT / "dataset_all" / "train.csv"))
    new = db.iloc[old_n:].reset_index(drop=True); grp = ph.station.values[old_n:]
    paths = [base / f for f in new.file_name]; truth = new[["Latitude", "Longitude"]].values
    nf = torch.load(HERE / "v7_newfeats.pt"); sd_c = torch.load(B.C_DIR / "model.pt", map_location="cpu")
    mod = B.load_module(B.C_DIR / "model.py", "c224eval"); cfg = mod.CONFIG

    # 0. consistency
    chk = B.new_feats(list(db.file_name[:16]), base); deq = lambda q, s: q.float() * s.float()
    cos = lambda a, b: torch.nn.functional.cosine_similarity(a.float().flatten(1), b.float().flatten(1)).min().item()
    log("0. recomputed vs stored rows of 16 old photos (min cosine): "
        f"feat {cos(chk['db_feat'], sd_c['db_feat'][:16]):.4f}, "
        f"cells {cos(deq(chk['db_cells_q8'], chk['db_cells_s8']), deq(sd_c['db_cells_q8'][:16], sd_c['db_cells_s8'][:16])):.4f}, "
        f"salad {cos(deq(chk['db_salad_q8'], chk['db_salad_s8']), deq(sd_c['db_salad_q8'][:16], sd_c['db_salad_s8'][:16])):.4f}, "
        f"vlad {cos(chk['db_vlad'], sd_c['db_vlad'][:16]):.4f}")

    # 1. C as is
    mC = mod.Model(B.C_DIR / "model.pt").eval()
    eC, tC = run(mC, paths, truth)
    log(f"1. C (old database) on {len(paths)} new photos ({len(set(grp))} groups): {stats(eC)}  [{tC / len(paths):.2f} s/photo]")

    # 2. half / half
    rng = np.random.default_rng(0); g = np.unique(grp); rng.shuffle(g); half = set(g[: len(g) // 2])
    inA = np.array([x in half for x in grp]); xy = B.to_xy(new.Latitude, new.Longitude, cfg)
    res = {7: np.zeros(len(paths)), 10: np.zeros(len(paths))}
    for q in (inA, ~inA):
        sd = B.assemble(sd_c, nf, np.where(~q)[0], xy)
        txt = B.model_text(sd, 7); vp = HERE / "_v7_eval_model.py"; vp.write_text(txt, encoding="utf-8")
        mv = B.load_module(vp, f"v7eval{int(q[0])}"); m = mv.Model(Path("__none__"))
        m.model.load_state_dict(sd, strict=False); m.model.dequantize(); m._dq_done = True; m.eval()
        qi = np.where(q)[0]
        for k in (7, 10):
            mv.SHORT_ALL = k
            e, t = run(m, [paths[i] for i in qi], truth[qi]); res[k][qi] = e
            log(f"   half ({len(qi)} queries, db {sd['db_xy'].shape[0]}), K {k}: {stats(e)}  [{t / len(qi):.2f} s/photo]")
        vp.unlink()
    log(f"2. same {len(paths)} photos:  C old db            {stats(eC)}")
    for k in (7, 10):
        log(f"   + other half of new photos, K {k:2d} {stats(res[k])}")

    # 3. v7 on the course samples
    sa_dir = ROOT / "5190 final template" / "train"; sa = pd.read_csv(sa_dir / "metadata.csv")
    m7 = B.load_module(ROOT / "submission_v7" / "model.py", "v7final").Model(ROOT / "submission_v7" / "model.pt").eval()
    e7, t7 = run(m7, [sa_dir / f for f in sa.file_name], sa[["Latitude", "Longitude"]].values)
    eCs, _ = run(mC, [sa_dir / f for f in sa.file_name], sa[["Latitude", "Longitude"]].values)
    log(f"3. 10 course samples: C {eCs.mean():.2f} m, v7 {e7.mean():.2f} m  ({t7:.1f} s)")


if __name__ == "__main__":
    main()
