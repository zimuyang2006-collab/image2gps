"""Learn the LoFTR acceptance rule on SYNTHETIC "never-seen object" photos, then test once on the 10 course samples.

Synthetic queries: the 100 own photos (same 100 as region_*.py), each with one object photo from insert_objects/
(trailer, fence, car, house, sign, excavator, dumpster; 3 unsuitable ones skipped) pasted over 40-70 % of the frame
(random size / position, RandomState(1)). Their true positions are known; own photos within 2.5 m are excluded from
the database (leave-station-out).
Pipeline (= submission): knn_mask (never-seen cells removed) -> answer A and top-30 shortlist; if >= 4 of 9 cells are
never seen (gate), LoFTR (long edge 256) vs each shortlisted photo, fundamental-matrix RANSAC inliers; accept the best
photo if  [rule]  else A.  Rules tried: best >= m (m in 10..40) and best/second >= r (r in 1.5..4) with best >= 8.
The rule with the lowest mean error on the GATED synthetic queries is chosen; then applied once to the 10 samples.
All inlier counts saved to v1/loftr_synth_calib_counts.npz.
Outputs: v1/loftr_synth_calib_out.txt, report_materials/results/loftr_synth_calib_out.txt,
         report_materials/results/loftr_synth_examples.jpg (first 12 synthetic queries)
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe loftr_synth_calib.py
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
EXCL, R_EARTH, N_OWN, K, K_KNN, T_KNN, LONG, GATE = 2.5, 6371000.0, 100, 30, 10, 0.1, 256, 5
SKIP = {"car_05.jpg", "house_01.jpg", "fence_02.jpg"}
MS, RS = [10, 12, 15, 18, 20, 25, 30, 40], [1.5, 2.0, 2.5, 3.0, 4.0]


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
    objs = [Image.open(p).convert("RGB") for p in sorted(OBJ.glob("*.jpg")) if p.name not in SKIP]

    # ---- synthetic queries ----
    rng = np.random.RandomState(1)
    own_idx = np.random.RandomState(0).choice(N, N_OWN, replace=False)
    synth = []
    for i in own_idx:
        im = ImageOps.exif_transpose(Image.open(db_paths[i])).convert("RGB")
        W, H = im.size
        area = rng.uniform(0.40, 0.70)
        o = objs[rng.randint(len(objs))]
        ar = o.width / o.height
        h = int(np.clip(math.sqrt(area * W * H / ar), 0.3 * H, H)); w = int(np.clip(h * ar, 0.3 * W, W))
        x0 = rng.randint(0, W - w + 1); y0 = rng.randint(int(0.2 * (H - h)), H - h + 1)     # objects sit low-ish
        im.paste(o.resize((w, h), Image.BICUBIC), (x0, y0))
        synth.append(im)
    sheet = Image.new("RGB", (6 * 192, 2 * 256), "white")
    for k, im in enumerate(synth[:12]):
        sheet.paste(im.resize((192, 256)), ((k % 6) * 192, (k // 6) * 256))
    sheet.save(ROOT / "report_materials" / "results" / "loftr_synth_examples.jpg")

    @torch.no_grad()
    def descr(items):
        out, kept = [], []
        for i in range(0, len(items), 32):
            x = torch.stack([sub._prepare(p) for p in items[i:i + 32]]).float()
            f4 = bb.features(x); keep = net.keep_cells(f4); kept.append(keep.sum(1))
            a = (keep.float() @ net.area.flatten(1)).clamp(max=1).view(-1, 1, 7, 7)
            g = bb.classifier((f4 * a).sum((2, 3), keepdim=True) / a.sum((2, 3), keepdim=True))
            out.append(F.normalize(g.float(), dim=1))
        return torch.cat(out), torch.cat(kept).numpy()

    gs, kept_s = descr(synth); gq, kept_q = descr(sa_paths)
    sims_s = (gs @ net.db_feat.t()).numpy(); sims_q = (gq @ net.db_feat.t()).numpy()
    print(f"synthetic queries passing the gate: {(kept_s <= GATE).sum()}/{N_OWN}", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lm = types.ModuleType("lv"); exec(compile(LOFTR_SRC, "lv", "exec"), lm.__dict__)
    lf = lm.LoFTR(pretrained=None); lf.load_state_dict(torch.load(CKPT, map_location="cpu")["state_dict"])
    lf = lf.eval().to(dev)

    def lt(img):
        g = (ImageOps.exif_transpose(Image.open(img)) if not isinstance(img, Image.Image) else img).convert("L")
        s = LONG / max(g.size)
        if s < 1:
            g = g.resize((round(g.size[0] * s), round(g.size[1] * s)), Image.BICUBIC)
        return torch.from_numpy(np.asarray(g, dtype=np.float32) / 255.0)[None, None].to(dev)

    def fmat(p1, p2):
        if len(p1) < 8:
            return 0
        cv2.setRNGSeed(0)
        _, m = cv2.findFundamentalMat(p1.astype(np.float32), p2.astype(np.float32), cv2.FM_RANSAC, 1.5, 0.999, 5000)
        return 0 if m is None else int(m.sum())

    cache = {}

    @torch.no_grad()
    def inliers(img, cands):
        fq = lf.extract_features(lt(img)); r = []
        for c in cands:
            if c not in cache:
                cache[c] = lf.extract_features(lt(db_paths[c]))
            o = lf({"features0": fq, "features1": cache[c]}); k = o["confidence"] >= 0.5
            r.append(fmat(o["keypoints0"][k].cpu().numpy(), o["keypoints1"][k].cpu().numpy()))
        return np.array(r)

    def knnA(srow, order):
        top = order[:K_KNN]; w = np.exp((srow[top] - srow[top].max()) / T_KNN); w /= w.sum()
        return w @ xydb[top]

    t0 = time.time(); S_rows = []                                         # (true, A, order30, counts) for gated synth
    for j, i in enumerate(own_idx):
        if kept_s[j] > GATE:
            continue
        d = np.linalg.norm(xydb - xydb[i], axis=1)
        order = np.argsort(-np.where(d <= EXCL, -np.inf, sims_s[j]))
        S_rows.append((xydb[i], knnA(sims_s[j], order), order[:K], inliers(synth[j], order[:K])))
        print(f"  synthetic {len(S_rows)}  {time.time() - t0:.0f} s", flush=True)

    def decide(A, order, v, rule):
        kind, th = rule; j = int(np.argmax(v)); b = v[j]; sec = max(np.sort(v)[-2], 1)
        ok = (b >= th) if kind == "abs" else (b >= 8 and b / sec >= th)
        return (xydb[order[j]] if ok else A), ok

    rules = [("abs", m) for m in MS] + [("ratio", r) for r in RS]
    base = np.mean([np.linalg.norm(A - t) for t, A, _, _ in S_rows])
    table = []
    for rule in rules:
        e, n_ok = [], 0
        for t, A, order, v in S_rows:
            p, ok = decide(A, order, v, rule); e.append(np.linalg.norm(p - t)); n_ok += ok
        table.append((rule, float(np.mean(e)), float(np.median(e)), n_ok))
    best = min(table, key=lambda x: x[1])

    L = [f"synthetic 'never-seen object' queries: {N_OWN} own photos + pasted object (40-70 % of frame); "
         f"{len(S_rows)} pass the gate (>= 4 of 9 cells never seen)",
         f"on those, knn_mask alone: mean {base:.2f} m", "", "rule                 mean    median  accepted"]
    for rule, mn, md, n_ok in table:
        L.append(f"{rule[0]:5s} {rule[1]:5}        {mn:6.2f}  {md:6.2f}  {n_ok:3d}/{len(S_rows)}"
                 + ("   <- chosen" if rule == best[0] else ""))
    L += ["", f"=== 10 course samples, chosen rule {best[0]} (gate: kept cells <= {GATE}) ===",
          "file          kept  A err | LoFTR best (dist)  2nd | used  | final err"]
    eA_all, e_all, counts_q = [], [], []
    for i, f in enumerate(sa.file_name):
        order = np.argsort(-sims_q[i]); A = knnA(sims_q[i], order)
        eA = float(np.linalg.norm(A - xyq[i])); pos, used, extra = A, "A", "   - (  not run)    -"
        if kept_q[i] <= GATE:
            v = inliers(sa_paths[i], order[:K]); counts_q.append(v); j = int(np.argmax(v))
            p, ok = decide(A, order[:K], v, best[0])
            extra = f"{v[j]:4d} ({np.linalg.norm(xydb[order[j]] - xyq[i]):5.1f} m) {np.sort(v)[-2]:4d}"
            if ok:
                pos, used = p, "LoFTR"
        e = float(np.linalg.norm(pos - xyq[i])); eA_all.append(eA); e_all.append(e)
        L.append(f"{f:13s} {kept_q[i]:4d} {eA:6.1f} | {extra} | {used:5s} | {e:6.1f}")
    L.append(f"\nmean: knn_mask {np.mean(eA_all):.2f} m  ->  knn_mask + gated LoFTR {np.mean(e_all):.2f} m   "
             f"(median {np.median(eA_all):.2f} -> {np.median(e_all):.2f})")
    L.append("Caveat: 10 test images only, 8 from one spot; synthetic objects do not simulate the season change.")
    out = "\n".join(L); print(out)
    np.savez(HERE / "loftr_synth_calib_counts.npz", synth_counts=np.array([r[3] for r in S_rows]),
             sample_counts=np.array(counts_q, dtype=object), kept_q=kept_q, kept_s=kept_s)
    (HERE / "loftr_synth_calib_out.txt").write_text(out + "\n", encoding="utf-8")
    (ROOT / "report_materials" / "results" / "loftr_synth_calib_out.txt").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
