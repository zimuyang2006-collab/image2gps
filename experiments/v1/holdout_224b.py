"""224-only pipeline, round 2 (queries only see the 224 x 224 squashed image from prepare_data).
Test photos are portrait 3:4 (course protocol: phone held upright; all samples and own photos are portrait), so the
224 x 224 image can be UN-squashed to 3:4 and resized to the database's scale. Variants:
  SALAD : s224  = query 224 sq  vs db 224 sq          | sup = query resized to 322 sq vs db 322 sq (v6 db)
  VLAD  : v224  = query 224 sq  vs db 224 sq (vocab 224) | vup = query unsquashed to 238x322 vs db long-322 (vocab 322)
  LoFTR : a  = query 224 sq vs db 224 sq                | b = query 224 sq vs db 240x320
          c  = query unsquashed 240x320 vs db 240x320   | d = query unsquashed 168x224 vs db 168x224
  m in {10, 15, 20, 25}; final rule ratio 0.3, inliers**2; K 7 sparse / 10 dense.
Reference: v6.1 (high-res queries) sparse 10.62, dense 6.30; 224 round 1 best balanced 11.37 / 7.10.
Output: v1/holdout_224b_out.txt (+ report_materials/results/)
Usage (from v1, TORCH_HOME=../dinov2_env/torch_home):  ..\\.venv5190\\Scripts\\python.exe holdout_224b.py
"""
import math, sys, time, types
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import transforms

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
ALL, HO = ROOT / "dataset_all" / "train.csv", ROOT / "dataset_holdout"
CKPT = ROOT / "loftr_env" / "torch_home" / "hub" / "checkpoints" / "loftr_outdoor.ckpt"
R = 6371000.0
sys.path.insert(0, str(HERE))
from dino_vlad import kmeans, vlad, MEAN, STD   # noqa: E402
import salad_model                               # noqa: E402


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
    sq = [transforms.Resize((224, 224))(im) for im in imgs]          # all the query side may use
    t0 = time.time()

    def norm(im):
        return (torch.from_numpy(np.asarray(im, dtype=np.float32) / 255).permute(2, 0, 1) - MEAN) / STD

    # SALAD: query 224 sq / query resized to 322 sq; db 224 sq (same as query) / db 322 sq (v6 file)
    sal = salad_model.load_salad(ROOT / "vpr_env" / "checkpoints").eval().to(dev)

    @torch.no_grad()
    def sal_feats(ims):
        return torch.cat([F.normalize(sal(torch.stack([norm(im) for im in ims[i:i + 32]]).to(dev)).float(), dim=1).cpu()
                          for i in range(0, len(ims), 32)]).numpy()

    S224 = sal_feats(sq); Sup = sal_feats([im.resize((322, 322), Image.BICUBIC) for im in sq])
    S322 = np.load(HERE / "salad_sq322.npz")["db"]; sal.cpu(); del sal
    print(f"salad done {time.time() - t0:.0f} s", flush=True)

    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True).eval().to(dev)

    @torch.no_grad()
    def tok(im):
        return F.normalize(dino.forward_features(norm(im)[None].to(dev))["x_norm_patchtokens"][0].float(), dim=1).cpu()

    T224 = [tok(im) for im in sq]
    T322 = [tok(im.resize((238, 322), Image.BICUBIC)) for im in imgs]               # db long edge 322 (17 x 23 patches)
    Tup = [tok(im.resize((238, 322), Image.BICUBIC)) for im in sq]                  # query un-squashed to the same size
    del dino

    def space(Tfit):
        torch.manual_seed(0)
        C = kmeans(torch.cat([Tfit[i][torch.randperm(len(Tfit[i]))[:100]] for i in itr]), 64)
        V = torch.stack([vlad(t, C) for t in Tfit]).numpy(); mu = V[itr].mean(0)
        _, _, Vt = np.linalg.svd(V[itr] - mu, full_matrices=False)

        def enc(Ts):
            X = (torch.stack([vlad(t, C) for t in Ts]).numpy() - mu) @ Vt[:256].T
            return X / np.linalg.norm(X, axis=1, keepdims=True)
        return enc

    e224 = space(T224); V224 = e224(T224)
    e322 = space(T322); V322 = e322(T322); Vup = e322(Tup)
    CX = np.load(HERE / "feat_dho.npz")["db"]
    print(f"vlad done {time.time() - t0:.0f} s", flush=True)
    sal_v = {"s224": (S224, S224), "sup": (Sup, S322)}
    vl_v = {"v224": (V224, V224), "vup": (Vup, V322)}

    lm = types.ModuleType("lv"); exec(compile(LOFTR_SRC, "lv", "exec"), lm.__dict__)
    lf = lm.LoFTR(pretrained=None); lf.load_state_dict(torch.load(CKPT, map_location="cpu")["state_dict"])
    lf = lf.eval().to(dev); fc, pc = {}, {}
    # (query image kind, db image kind) per LoFTR mode
    LMODES = {"a": ("q224", "d224"), "b": ("q224", "d320"), "c": ("q320", "d320"), "d": ("q168", "d168")}

    def grey(i, kind):
        if kind == "q224":
            g = sq[i]
        elif kind == "q320":
            g = sq[i].resize((240, 320), Image.BICUBIC)
        elif kind == "q168":
            g = sq[i].resize((168, 224), Image.BICUBIC)
        elif kind == "d224":
            g = transforms.Resize((224, 224))(imgs[i])
        elif kind == "d320":
            g = imgs[i].resize((240, 320), Image.BICUBIC)
        else:
            g = imgs[i].resize((168, 224), Image.BICUBIC)
        return torch.from_numpy(np.asarray(g.convert("L"), dtype=np.float32) / 255.0)[None, None].to(dev)

    @torch.no_grad()
    def inl(q, c, mode):
        if (q, c, mode) not in pc:
            kq, kd = LMODES[mode]
            for i, k in ((q, kq), (c, kd)):
                if (i, k) not in fc:
                    fc[(i, k)] = lf.extract_features(grey(i, k))
            o = lf({"features0": fc[(q, kq)], "features1": fc[(c, kd)]}); k = o["confidence"] >= 0.5
            a, b = o["keypoints0"][k].cpu().numpy(), o["keypoints1"][k].cpu().numpy(); v = 0
            if len(a) >= 8:
                cv2.setRNGSeed(0)
                _, mk = cv2.findFundamentalMat(a.astype(np.float32), b.astype(np.float32), cv2.FM_RANSAC, 1.5, 0.999, 5000)
                v = 0 if mk is None else int(mk.sum())
            pc[(q, c, mode)] = v
        return pc[(q, c, mode)]

    z = lambda s: (s - s.mean()) / s.std()
    station_mates = [np.where((Dist[q] <= 2.5) & (np.arange(len(al)) != q))[0] for q in iva]
    dbs = {"sparse": ([itr] * len(iva), 7), "dense": ([np.concatenate([itr, sm]) for sm in station_mates], 10)}
    out = ["holdout 224-only round 2 (ref v6.1 high-res: sparse 10.62 / dense 6.30; round 1: 11.37 / 7.10)",
           " database  salad vlad  LoFTR   m |  mean  median  >25m  >50m"]
    for dbn, (DBS, K) in dbs.items():
        for sn, (sq_, sd_) in sal_v.items():
            for vn, (vq_, vd_) in vl_v.items():
                lists = []
                for qi, q in enumerate(iva):
                    db = DBS[qi]
                    s = z(CX[q] @ CX[db].T) + z(vq_[q] @ vd_[db].T) + z(sq_[q] @ sd_[db].T)
                    o = db[np.argsort(-s)][:K]; sv = np.sort(s)[::-1][:3]
                    w3 = np.exp((sv - sv[0]) / 0.2); w3 /= w3.sum(); lists.append((q, o, w3 @ P[o[:3]]))
                eA = np.array([np.linalg.norm(A - P[q]) for q, _, A in lists])
                out.append(f" {dbn:8s}  {sn:5s} {vn:5s} A only  | {eA.mean():6.2f} {np.median(eA):6.2f} "
                           f"{(eA > 25).mean():5.1%} {(eA > 50).mean():5.1%}")
                for lmode in LMODES:
                    V_ = {q: np.array([inl(q, c, lmode) for c in o], dtype=float) for q, o, _ in lists}
                    for m in (10, 15, 20, 25):
                        e = []
                        for q, o, A in lists:
                            v = V_[q]; b = v.max()
                            if b >= m:
                                sel = v >= max(m, 0.3 * b); w = v[sel] ** 2; p = (w @ P[o[sel]]) / w.sum()
                            else:
                                p = A
                            e.append(np.linalg.norm(p - P[q]))
                        e = np.array(e)
                        out.append(f" {dbn:8s}  {sn:5s} {vn:5s} {lmode:5s} {m:3d} | {e.mean():6.2f} {np.median(e):6.2f} "
                                   f"{(e > 25).mean():5.1%} {(e > 50).mean():5.1%}")
                print(f"  {dbn} {sn} {vn} done {time.time() - t0:.0f} s", flush=True)
    txt = "\n".join(out); print(txt)
    (HERE / "holdout_224b_out.txt").write_text(txt + "\n", encoding="utf-8")
    (ROOT / "report_materials" / "results" / "holdout_224b_out.txt").write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
