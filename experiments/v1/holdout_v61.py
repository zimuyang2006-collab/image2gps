"""v6.1 holdout tests on top of the v6 pipeline (cnx + vlad + salad_sq retrieval, LoFTR 320, m=20; K=7 sparse / 10 dense):
  (2) database GPS denoising: each database photo's coordinate -> mean of database photos within r m (r = 0 / 2.5 / 4)
  (3) final-position rule: candidates with inliers >= max(m, ratio*best), weight inliers**power, optional blend with A
Pair inliers are cached in v1/holdout_pc320.pkl (reused by later runs).
Optional arg: path to an alternative SALAD descriptor npz (key 'db', 1080 rows) to replace salad_sq322.npz
(used to test compressed SALAD weights).
Output: v1/holdout_v61_out.txt (+ copy in report_materials/results/), or *_<tag>.txt when an npz is given.
Usage (from v1, TORCH_HOME=../dinov2_env/torch_home):  ..\\.venv5190\\Scripts\\python.exe holdout_v61.py [salad.npz]
"""
import math, pickle, sys, time, types
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
ALL, HO = ROOT / "dataset_all" / "train.csv", ROOT / "dataset_holdout"
CKPT = ROOT / "loftr_env" / "torch_home" / "hub" / "checkpoints" / "loftr_outdoor.ckpt"
PC_FILE = HERE / "holdout_pc320.pkl"
R, L, M = 6371000.0, 320, 20
sys.path.insert(0, str(HERE))
from dino_vlad import kmeans, vlad, MEAN, STD   # noqa: E402


def main():
    from loftr_vendor_src import LOFTR_SRC
    salad_npz = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "salad_sq322.npz"
    tag = "" if len(sys.argv) == 1 else "_" + salad_npz.stem
    al = pd.read_csv(ALL); tr = pd.read_csv(HO / "train.csv"); va = pd.read_csv(HO / "val.csv")
    row = {f: i for i, f in enumerate(al.file_name)}
    itr = np.array([row[f] for f in tr.file_name]); iva = np.array([row[f] for f in va.file_name])
    lat0, lon0 = al.Latitude.mean(), al.Longitude.mean()
    P = np.stack([R * np.radians(al.Longitude - lon0) * math.cos(math.radians(lat0)), R * np.radians(al.Latitude - lat0)], 1)
    Dist = np.linalg.norm(P[:, None] - P[None], axis=-1)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    imgs = [ImageOps.exif_transpose(Image.open(ALL.parent / f)).convert("RGB") for f in al.file_name]

    vl_cache = HERE / "holdout_vlad322_ho.npy"
    if vl_cache.exists():
        VL = np.load(vl_cache)
    else:
        dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True).eval().to(dev)

        def tok(im, Lr=322):
            s = Lr / max(im.size); w = max(14, round(im.width * s / 14) * 14); h = max(14, round(im.height * s / 14) * 14)
            x = torch.from_numpy(np.asarray(im.resize((w, h), Image.BICUBIC), dtype=np.float32) / 255).permute(2, 0, 1)
            with torch.no_grad():
                return F.normalize(dino.forward_features((((x - MEAN) / STD)[None]).to(dev))["x_norm_patchtokens"][0].float(), dim=1).cpu()

        T = [tok(im) for im in imgs]; torch.manual_seed(0)
        C = kmeans(torch.cat([T[i][torch.randperm(len(T[i]))[:100]] for i in itr]), 64)
        V = torch.stack([vlad(t, C) for t in T]).numpy(); mu = V[itr].mean(0)
        _, _, Vt = np.linalg.svd(V[itr] - mu, full_matrices=False)
        VL = (V - mu) @ Vt[:256].T; VL /= np.linalg.norm(VL, axis=1, keepdims=True); np.save(vl_cache, VL)
        del dino
    feats = [np.load(HERE / "feat_dho.npz")["db"], VL, np.load(salad_npz)["db"]]
    print("features done", flush=True)

    lm = types.ModuleType("lv"); exec(compile(LOFTR_SRC, "lv", "exec"), lm.__dict__)
    lf = lm.LoFTR(pretrained=None); lf.load_state_dict(torch.load(CKPT, map_location="cpu")["state_dict"])
    lf = lf.eval().to(dev); fc = {}
    pc = pickle.loads(PC_FILE.read_bytes()) if PC_FILE.exists() else {}
    n_pc0 = len(pc)

    def grey(i):
        g = imgs[i].convert("L"); s = L / max(g.size)
        g = g.resize((round(g.size[0] * s), round(g.size[1] * s)), Image.BICUBIC) if s < 1 else g
        return torch.from_numpy(np.asarray(g, dtype=np.float32) / 255.0)[None, None].to(dev)

    @torch.no_grad()
    def inl(q, c):
        if (q, c) not in pc:
            for i in (q, c):
                if i not in fc:
                    fc[i] = lf.extract_features(grey(i))
            o = lf({"features0": fc[q], "features1": fc[c]}); k = o["confidence"] >= 0.5
            a, b = o["keypoints0"][k].cpu().numpy(), o["keypoints1"][k].cpu().numpy(); v = 0
            if len(a) >= 8:
                cv2.setRNGSeed(0)
                _, mk = cv2.findFundamentalMat(a.astype(np.float32), b.astype(np.float32), cv2.FM_RANSAC, 1.5, 0.999, 5000)
                v = 0 if mk is None else int(mk.sum())
            pc[(q, c)] = v
        return pc[(q, c)]

    z = lambda s: (s - s.mean()) / s.std()
    station_mates = [np.where((Dist[q] <= 2.5) & (np.arange(len(al)) != q))[0] for q in iva]
    dbs = {"sparse": ([itr] * len(iva), 7), "dense": ([np.concatenate([itr, sm]) for sm in station_mates], 10)}
    out = [f"holdout v6.1 tests (cnx+vlad+salad, LoFTR {L}, m={M}); salad = {salad_npz.name}",
           " database  coords   ratio pow  blendA |  mean  median  >25m  >50m"]
    t0 = time.time()
    for dbn, (DBS, K) in dbs.items():
        lists = []
        for qi, q in enumerate(iva):
            db = DBS[qi]; s = sum(z(f[q] @ f[db].T) for f in feats)
            o = db[np.argsort(-s)][:K]; sv = np.sort(s)[::-1][:3]
            w3 = np.exp((sv - sv[0]) / 0.2); w3 /= w3.sum()
            lists.append((q, db, o, w3, np.array([inl(q, c) for c in o], dtype=float)))
        print(f"  {dbn} LoFTR done {time.time() - t0:.0f} s", flush=True)
        for r in (0.0, 2.5, 4.0):
            def coords(db, idx):
                if r == 0:
                    return P[idx]
                d = Dist[np.ix_(idx, db)] <= r
                return (d.astype(float) @ P[db]) / d.sum(1, keepdims=True)
            for ratio in (0.3, 0.5, 0.7, 1.0):
                for pw in (1, 2):
                    for al_ in (0.0, 0.2):
                        e = []
                        for q, db, o, w3, v in lists:
                            Pc = coords(db, o); A = w3 @ Pc[:3]; b = v.max()
                            if b >= M:
                                sel = v >= max(M, ratio * b); w = v[sel] ** pw
                                p = (w @ Pc[sel]) / w.sum(); p = (1 - al_) * p + al_ * A
                            else:
                                p = A
                            e.append(np.linalg.norm(p - P[q]))
                        e = np.array(e)
                        out.append(f" {dbn:8s}  r={r:3.1f}   {ratio:4.1f} {pw:3d}   {al_:4.1f}  | {e.mean():6.2f} {np.median(e):6.2f} "
                                   f"{(e > 25).mean():5.1%} {(e > 50).mean():5.1%}")
    if len(pc) > n_pc0:
        PC_FILE.write_bytes(pickle.dumps(pc))
    txt = "\n".join(out); print(txt)
    (HERE / f"holdout_v61_out{tag}.txt").write_text(txt + "\n", encoding="utf-8")
    (ROOT / "report_materials" / "results" / f"holdout_v61_out{tag}.txt").write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
