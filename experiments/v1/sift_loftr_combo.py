"""SIFT + LoFTR together, learned without the samples.
Decision per test photo (all signals computable at test time):
  1. knn_mask -> answer A, 30 candidates, kept 3x3 cells
  2. SIFT (512 px) on the 30 candidates; if best >= ms ("SIFT sure"): answer from SIFT by rule
       single : position of the best photo
       multi  : inlier-weighted mean of candidates with >= half the best inliers
       multiA : average of 'multi' and A
  3. otherwise, if kept <= 5 (gate): LoFTR (256 px) on the 30 candidates, best >= 15 -> that photo
  4. otherwise A
ms and the rule are chosen on LEARNING data = 100 own photos leave-station-out (normal photos) + the 78 gated
synthetic pasted-object photos (same as loftr_synth_calib.py), by mean error over both; then the 10 samples once.
All counts saved to v1/sift_loftr_combo_counts.npz.
Outputs: v1/sift_loftr_combo_out.txt, report_materials/results/sift_loftr_combo_out.txt
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe sift_loftr_combo.py
"""
import importlib.util, math, sys, time, types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SUB = ROOT / "submission_knn_mask"
DB_CSV, SAMP = ROOT / "dataset_all" / "train.csv", ROOT / "5190 final template" / "train"
OBJ = ROOT / "insert_objects"
CKPT = ROOT / "loftr_env" / "torch_home" / "hub" / "checkpoints" / "loftr_outdoor.ckpt"
EXCL, R_EARTH, N_OWN, K, K_KNN, T_KNN, LONG, GATE, LM = 2.5, 6371000.0, 100, 30, 10, 0.1, 256, 5, 15
SKIP = {"car_05.jpg", "house_01.jpg", "fence_02.jpg"}
MSS, RULES = [30, 40, 50, 60, 80, 100, 10 ** 9], ["single", "multi", "multiA"]


def main():
    import cv2, pandas as pd, torch, torch.nn.functional as F
    from PIL import Image, ImageOps
    sys.path.insert(0, str(HERE))
    from loftr_vendor_src import LOFTR_SRC

    spec = importlib.util.spec_from_file_location("knn_mask_sub", SUB / "model.py")
    mod = importlib.util.module_from_spec(spec); sys.modules["knn_mask_sub"] = mod; spec.loader.exec_module(mod)
    sub = mod.Model(SUB / "model.pt").eval(); net = sub.model; bb = net.backbone
    S = sub.cfg["scale_m"]; lat0, lon0 = sub.cfg["origin"]
    xydb = net.db_xy.numpy().astype(np.float64) * S
    db = pd.read_csv(DB_CSV); sa = pd.read_csv(SAMP / "metadata.csv")
    db_paths = [DB_CSV.parent / f for f in db.file_name]; sa_paths = [SAMP / f for f in sa.file_name]
    N = len(db)
    xyq = np.stack([R_EARTH * np.radians(sa.Longitude - lon0) * math.cos(math.radians(lat0)),
                    R_EARTH * np.radians(sa.Latitude - lat0)], 1)
    load = lambda p: ImageOps.exif_transpose(Image.open(p)).convert("RGB")
    objs = [Image.open(p).convert("RGB") for p in sorted(OBJ.glob("*.jpg")) if p.name not in SKIP]
    own_idx = np.random.RandomState(0).choice(N, N_OWN, replace=False)
    rng = np.random.RandomState(1); synth = []
    for i in own_idx:
        im = load(db_paths[i]); W, H = im.size
        area = rng.uniform(0.40, 0.70); o = objs[rng.randint(len(objs))]; ar = o.width / o.height
        h = int(np.clip(math.sqrt(area * W * H / ar), 0.3 * H, H)); w = int(np.clip(h * ar, 0.3 * W, W))
        x0 = rng.randint(0, W - w + 1); y0 = rng.randint(int(0.2 * (H - h)), H - h + 1)
        im.paste(o.resize((w, h), Image.BICUBIC), (x0, y0)); synth.append(im)

    @torch.no_grad()
    def knn(items, masked):
        G, KP = [], []
        for i in range(0, len(items), 16):
            x = torch.stack([sub._prepare(p) for p in items[i:i + 16]]).float()
            f4 = bb.features(x); keep = net.keep_cells(f4); KP.append(keep.sum(1))
            if masked:
                a = (keep.float() @ net.area.flatten(1)).clamp(max=1).view(-1, 1, 7, 7)
                g = bb.classifier((f4 * a).sum((2, 3), keepdim=True) / a.sum((2, 3), keepdim=True))
            else:
                g = bb.classifier(bb.avgpool(f4))
            G.append(F.normalize(g.float(), dim=1))
        return (torch.cat(G) @ net.db_feat.t()).numpy(), torch.cat(KP).numpy()

    own_imgs = [load(db_paths[i]) for i in own_idx]
    so, ko = knn(own_imgs, False)          # normal own photos: whole image (as recall/mode_vote experiments)
    ss, ks = knn(synth, True); sq, kq = knn([load(p) for p in sa_paths], True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lm = types.ModuleType("lv"); exec(compile(LOFTR_SRC, "lv", "exec"), lm.__dict__)
    lf = lm.LoFTR(pretrained=None); lf.load_state_dict(torch.load(CKPT, map_location="cpu")["state_dict"])
    lf = lf.eval().to(dev)
    sift = cv2.SIFT_create(nfeatures=2000); bf = cv2.BFMatcher(cv2.NORM_L2)

    def grey(im, long):
        g = im.convert("L"); s = long / max(g.size)
        if s < 1:
            g = g.resize((round(g.size[0] * s), round(g.size[1] * s)), Image.BICUBIC)
        return np.asarray(g, dtype=np.uint8)

    def fmat(p1, p2):
        if len(p1) < 8:
            return 0
        cv2.setRNGSeed(0)
        _, m = cv2.findFundamentalMat(p1.astype(np.float32), p2.astype(np.float32), cv2.FM_RANSAC, 1.5, 0.999, 5000)
        return 0 if m is None else int(m.sum())

    def sift_kp(g):
        k, d = sift.detectAndCompute(g, None)
        if d is None or len(k) < 8:
            return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
        return np.float32([p.pt for p in k]), np.sqrt(d / (d.sum(1, keepdims=True) + 1e-7)).astype(np.float32)

    sc, lc = {}, {}
    T = lambda g: torch.from_numpy(g.astype(np.float32) / 255.0)[None, None].to(dev)

    def sift_counts(im, cands):
        q = sift_kp(grey(im, 512)); r = []
        for c in cands:
            if c not in sc:
                sc[c] = sift_kp(grey(load(db_paths[c]), 512))
            (pa, da), (pb, db_) = q, sc[c]
            if len(da) < 8 or len(db_) < 8:
                r.append(0); continue
            good = [m[0] for m in bf.knnMatch(da, db_, k=2) if len(m) == 2 and m[0].distance < 0.8 * m[1].distance]
            r.append(fmat(pa[[m.queryIdx for m in good]], pb[[m.trainIdx for m in good]]) if len(good) >= 8 else 0)
        return np.array(r)

    @torch.no_grad()
    def loftr_counts(im, cands):
        fq = lf.extract_features(T(grey(im, LONG))); r = []
        for c in cands:
            if c not in lc:
                lc[c] = lf.extract_features(T(grey(load(db_paths[c]), LONG)))
            o = lf({"features0": fq, "features1": lc[c]}); k = o["confidence"] >= 0.5
            r.append(fmat(o["keypoints0"][k].cpu().numpy(), o["keypoints1"][k].cpu().numpy()))
        return np.array(r)

    def knnA(srow, order):
        top = order[:K_KNN]; w = np.exp((srow[top] - srow[top].max()) / T_KNN); w /= w.sum()
        return w @ xydb[top]

    def make(kind, im, true, srow, kept, excl_xy=None):
        s = srow if excl_xy is None else np.where(np.linalg.norm(xydb - excl_xy, axis=1) <= EXCL, -np.inf, srow)
        order = np.argsort(-s); c = order[:K]
        lfc = loftr_counts(im, c) if kept <= GATE else None
        return dict(kind=kind, true=true, A=knnA(s, order), c=c, kept=kept, sift=sift_counts(im, c), loftr=lfc)

    t0 = time.time(); rows = []
    for j, i in enumerate(own_idx):
        rows.append(make("own", own_imgs[j], xydb[i], so[j], ko[j], xydb[i]))
        if kj := ks[j] <= GATE:
            rows.append(make("synth", synth[j], xydb[i], ss[j], ks[j], xydb[i]))
        print(f"  learning {j + 1}/{N_OWN}  {time.time() - t0:.0f} s", flush=True)
    srows = [make("sample", load(p), xyq[i], sq[i], kq[i]) for i, p in enumerate(sa_paths)]

    def decide(r, ms, rule):
        v = r["sift"]; b = v.max()
        if b >= ms:
            j = int(np.argmax(v)); P1 = xydb[r["c"][j]]
            if rule == "single":
                return P1, "SIFT"
            sel = v >= 0.5 * b; Pm = (v[sel] @ xydb[r["c"][sel]]) / v[sel].sum()
            return (Pm if rule == "multi" else 0.5 * (Pm + r["A"])), "SIFT"
        if r["loftr"] is not None and r["loftr"].max() >= LM:
            return xydb[r["c"][int(np.argmax(r["loftr"]))]], "LoFTR"
        return r["A"], "A"

    err = lambda rs, ms, rule: np.array([np.linalg.norm(decide(r, ms, rule)[0] - r["true"]) for r in rs])
    own = [r for r in rows if r["kind"] == "own"]; syn = [r for r in rows if r["kind"] == "synth"]
    L = [f"learning data: {len(own)} normal own photos (LSO) + {len(syn)} gated synthetic photos; LoFTR threshold {LM}",
         "", "ms      rule     own LSO   synthetic   both    | samples (shown only)"]
    best, bestv = None, 1e9
    for ms in MSS:
        for rule in RULES:
            if ms == 10 ** 9 and rule != "single":
                continue
            eo, es = err(own, ms, rule), err(syn, ms, rule); both = np.concatenate([eo, es]).mean()
            L.append(f"{'off' if ms == 10 ** 9 else ms:>4}   {rule:7s}  {eo.mean():7.2f}   {es.mean():8.2f}   {both:6.2f}"
                     f"   | {err(srows, ms, rule).mean():6.2f}")
            if both < bestv:
                best, bestv = (ms, rule), both
    L += ["", f"chosen on learning data: SIFT sure if >= {best[0]} inliers, answer = {best[1]}", "",
          "=== 10 course samples ===", "file          kept  A err | SIFT best | LoFTR best | used  | final err"]
    fe = []
    for r, f in zip(srows, sa.file_name):
        p, how = decide(r, *best); e = float(np.linalg.norm(p - r["true"])); fe.append(e)
        L.append(f"{f:13s} {r['kept']:4d} {np.linalg.norm(r['A'] - r['true']):6.1f} | {r['sift'].max():9d} | "
                 f"{(r['loftr'].max() if r['loftr'] is not None else -1):10d} | {how:5s} | {e:6.1f}")
    L.append(f"mean: knn_mask {np.mean([np.linalg.norm(r['A'] - r['true']) for r in srows]):.2f} m -> {np.mean(fe):.2f} m"
             f"   (current submission_loftr: 6.66 m)")
    L.append("Caveat: 10 test images only, 8 from one spot; synthetic photos do not simulate the season change.")
    out = "\n".join(L); print(out)
    np.savez(HERE / "sift_loftr_combo_counts.npz",
             **{f"{k}_{n}": np.array([r[k] if r[k] is not None else np.zeros(K, int) for r in rs])
                for n, rs in (("own", own), ("synth", syn), ("sample", srows)) for k in ("sift", "loftr", "c")})
    (HERE / "sift_loftr_combo_out.txt").write_text(out + "\n", encoding="utf-8")
    (ROOT / "report_materials" / "results" / "sift_loftr_combo_out.txt").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
