"""Two-stage choice on the holdout split: (1) LoFTR keeps candidates of the SAME SCENE (>= M inliers),
(2) among them the photo with the most SIMILAR VIEWPOINT is chosen.
Viewpoint signals from the RANSAC inliers of each pair (grey long edge 256, focal length assumed from the iPhone main
camera, 26 mm equivalent -> f = 26/43.27 * image diagonal in pixels):
  scale   median ratio of distances between inlier pairs, query / candidate  (1 = same distance to the scene)
  rot     rotation angle between the two cameras from the essential matrix (cv2.findEssentialMat + recoverPose)
  fwd     |z| of the unit translation (1 = moved along the viewing direction, the ambiguous case)
Rules compared (no fitted parameters except where noted):
  most      most inliers (current)
  scale     smallest |log scale|
  rot       smallest rotation
  both      smallest |log scale| + rot/30deg
  wscore    inliers * exp(-|log scale|/0.3) * exp(-rot/30)
Retrieval = DINOv2 cls448 + D_ho (top-3, T=0.2) as answer A; K = 30 candidates. Database 984, queries 96.
Output: v1/holdout_loftr_view_out.txt, report_materials/results/holdout_loftr_view_out.txt
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe holdout_loftr_view.py
"""
import importlib.util, math, sys, time, types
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
R, K, LONG = 6371000.0, 30, 256


def main():
    sys.path.insert(0, str(HERE))
    from loftr_vendor_src import LOFTR_SRC
    al = pd.read_csv(ALL); tr = pd.read_csv(HO / "train.csv"); va = pd.read_csv(HO / "val.csv")
    row = {f: i for i, f in enumerate(al.file_name)}
    itr = np.array([row[f] for f in tr.file_name]); iva = np.array([row[f] for f in va.file_name])
    lat0, lon0 = al.Latitude.mean(), al.Longitude.mean()
    P = np.stack([R * np.radians(al.Longitude - lon0) * math.cos(math.radians(lat0)), R * np.radians(al.Latitude - lat0)], 1)
    load = lambda i: ImageOps.exif_transpose(Image.open(ALL.parent / al.file_name[i])).convert("RGB")
    spec = importlib.util.spec_from_file_location("dho", HERE / "runs" / "D_ho" / "model.py")
    mod = importlib.util.module_from_spec(spec); sys.modules["dho"] = mod; spec.loader.exec_module(mod)
    m = mod.Model(HERE / "runs" / "D_ho" / "model.pt").eval(); bb = m.model.backbone
    with torch.no_grad():
        D = torch.cat([F.normalize(bb.classifier(bb.avgpool(bb.features(torch.stack(
            [m._prepare(load(i)) for i in range(s, min(s + 32, len(al)))]).float()))).float(), dim=1)
            for s in range(0, len(al), 32)]).numpy()
    dn = np.load(HERE / "dino_cls448.npz")["db"]
    z = lambda S: (S - S.mean(1, keepdims=True)) / S.std(1, keepdims=True)
    S = z(D[iva] @ D[itr].T) + z(dn[iva] @ dn[itr].T)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lm = types.ModuleType("lv"); exec(compile(LOFTR_SRC, "lv", "exec"), lm.__dict__)
    lf = lm.LoFTR(pretrained=None); lf.load_state_dict(torch.load(CKPT, map_location="cpu")["state_dict"])
    lf = lf.eval().to(dev)

    def grey(i):
        g = load(i).convert("L"); s = LONG / max(g.size)
        g = g.resize((round(g.size[0] * s), round(g.size[1] * s)), Image.BICUBIC) if s < 1 else g
        return torch.from_numpy(np.asarray(g, dtype=np.float32) / 255.0)[None, None].to(dev)

    rng = np.random.RandomState(0)

    def view(p0, p1, shape0, shape1):
        """inlier points -> (n, scale, rot_deg, fwd)."""
        if len(p0) < 8:
            return 0, 1.0, 180.0, 1.0
        cv2.setRNGSeed(0)
        _, mk = cv2.findFundamentalMat(p0.astype(np.float32), p1.astype(np.float32), cv2.FM_RANSAC, 1.5, 0.999, 5000)
        if mk is None or mk.sum() < 8:
            return (0 if mk is None else int(mk.sum())), 1.0, 180.0, 1.0
        a, b = p0[mk.ravel() > 0], p1[mk.ravel() > 0]; n = len(a)
        i, j = rng.randint(0, n, 300), rng.randint(0, n, 300); ok = i != j
        da, db_ = np.linalg.norm(a[i[ok]] - a[j[ok]], axis=1), np.linalg.norm(b[i[ok]] - b[j[ok]], axis=1)
        keep = (da > 2) & (db_ > 2)
        scale = float(np.median(da[keep] / db_[keep])) if keep.sum() > 5 else 1.0
        h0, w0 = shape0; h1, w1 = shape1
        f0, f1 = 26 / 43.27 * math.hypot(w0, h0), 26 / 43.27 * math.hypot(w1, h1)
        n0 = (a - [w0 / 2, h0 / 2]) / f0; n1 = (b - [w1 / 2, h1 / 2]) / f1                   # normalised coordinates
        try:
            E, em = cv2.findEssentialMat(n0, n1, np.eye(3), method=cv2.RANSAC, prob=0.999, threshold=1.5 / f0)
            if E is None or E.shape != (3, 3):
                return n, scale, 180.0, 1.0
            _, Rm, t, _ = cv2.recoverPose(E, n0, n1, np.eye(3), mask=em)
        except cv2.error:
            return n, scale, 180.0, 1.0                           # degenerate point set: viewpoint unknown
        rot = float(np.degrees(np.arccos(np.clip((np.trace(Rm) - 1) / 2, -1, 1))))
        return n, scale, rot, float(abs(t[2, 0]))

    t0 = time.time(); rows = []
    with torch.no_grad():
        cache = {}
        for q in range(len(iva)):
            o = np.argsort(-S[q])[:K]; gq = grey(iva[q]); fq = lf.extract_features(gq); vv = []
            for c in itr[o]:
                if c not in cache:
                    gc = grey(c); cache[c] = (lf.extract_features(gc), tuple(gc.shape[-2:]))
                out = lf({"features0": fq, "features1": cache[c][0]}); k = out["confidence"] >= 0.5
                vv.append(view(out["keypoints0"][k].cpu().numpy(), out["keypoints1"][k].cpu().numpy(),
                               tuple(gq.shape[-2:]), cache[c][1]))
            v = S[q, o[:3]]; w = np.exp((v - v.max()) / 0.2); w /= w.sum()
            rows.append((P[iva[q]], w @ P[itr[o[:3]]], itr[o], np.array(vv)))
    print(f"LoFTR + pose done {time.time() - t0:.0f} s", flush=True)

    def choose(vv, rule, M):
        n, sc, rot, fwd = vv.T; ok = n >= M
        if not ok.any():
            return None
        ls = np.abs(np.log(np.maximum(sc, 1e-3)))
        key = {"most": -n, "scale": ls, "rot": rot, "both": ls + rot / 30,
               "wscore": -(n * np.exp(-ls / 0.3) * np.exp(-rot / 30))}[rule]
        key = np.where(ok, key, np.inf)
        return int(np.argmin(key))

    L = ["holdout (96 photos of 14 unseen stations, database 984); retrieval DINOv2 cls448 + D_ho; K = 30",
         f"retrieval only (A): mean {np.mean([np.linalg.norm(a - t) for t, a, _, _ in rows]):.2f} m", "",
         " rule     M   mean  median   >25m  accepted"]
    for rule in ("most", "scale", "rot", "both", "wscore"):
        for M in (15, 20, 30):
            e, acc = [], 0
            for t, a, c, vv in rows:
                j = choose(vv, rule, M); p = a if j is None else P[c[j]]; acc += j is not None
                e.append(np.linalg.norm(p - t))
            e = np.array(e)
            L.append(f" {rule:7s} {M:3d}  {e.mean():6.2f}  {np.median(e):6.2f}  {(e > 25).mean():5.1%}  {acc:3d}/96")
    # do the viewpoint signals separate near (<10 m) from far (>25 m) same-scene candidates?
    near, far = [], []
    for t, a, c, vv in rows:
        d = np.linalg.norm(P[c] - t, axis=1); ok = vv[:, 0] >= 15
        near += [x for x in vv[ok & (d < 10)]]; far += [x for x in vv[ok & (d > 25)]]
    near, far = np.array(near), np.array(far)
    L += ["", "same-scene candidates (>= 15 inliers): photo within 10 m vs photo > 25 m from the held-out photo",
          f"  count            {len(near):6d}  {len(far):6d}",
          f"  inliers median   {np.median(near[:, 0]):6.0f}  {np.median(far[:, 0]):6.0f}",
          f"  |log scale| med  {np.median(np.abs(np.log(near[:, 1]))):6.2f}  {np.median(np.abs(np.log(far[:, 1]))):6.2f}",
          f"  rotation med deg {np.median(near[:, 2]):6.1f}  {np.median(far[:, 2]):6.1f}",
          f"  forward |t_z| med{np.median(near[:, 3]):6.2f}  {np.median(far[:, 3]):6.2f}"]
    out = "\n".join(L); print(out)
    (HERE / "holdout_loftr_view_out.txt").write_text(out + "\n", encoding="utf-8")
    (ROOT / "report_materials" / "results" / "holdout_loftr_view_out.txt").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
