"""Compare improvements of the LoFTR step (all thresholds learned on SYNTHETIC pasted-object photos, then the 10
course samples evaluated once). Same synthetic set as loftr_synth_calib.py (RandomState(1) paste on the same 100 own
photos), same gate (>= 4 of 9 never-seen 3x3 cells) and shortlist (top-30 knn_mask), LoFTR long edge 256.
  V0  current submission: LoFTR on the whole grey image
  V1  V0, but matches whose test-photo point lies in a never-seen FINE location are dropped before RANSAC
      (fine mask: each of the 7x7 stage-4 locations vs the stored 3x3 own-photo cells at neighbouring positions,
       floor = 5th percentile on own photos, leave-station-out -- same rule as the 3x3 floor)
  V2  V1 + LoFTR on a crop of the seen area (bounding box of seen fine locations, from the original image) at 256
  V3  V2 with a SIFT check first (512 px, RootSIFT, ratio 0.8, F-RANSAC 1.5 px): >= 50 inliers -> that photo
      (for every photo, gated or not); otherwise V2 for gated photos, knn_mask answer for the others
For each variant the LoFTR acceptance threshold m (best photo >= m inliers) is chosen on the synthetic set.
Outputs: v1/loftr_v2_experiments_out.txt, report_materials/results/loftr_v2_experiments_out.txt
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe loftr_v2_experiments.py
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
EXCL, R_EARTH, N_OWN, K, K_KNN, T_KNN, LONG, GATE, SIFT_M = 2.5, 6371000.0, 100, 30, 10, 0.1, 256, 5, 50
SKIP = {"car_05.jpg", "house_01.jpg", "fence_02.jpg"}
MS = [8, 10, 12, 15, 18, 20, 25, 30]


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
    own_idx = np.random.RandomState(0).choice(N, N_OWN, replace=False)
    load = lambda p: ImageOps.exif_transpose(Image.open(p)).convert("RGB")

    # ---- synthetic queries (identical to loftr_synth_calib.py) ----
    rng = np.random.RandomState(1); synth = []
    for i in own_idx:
        im = load(db_paths[i]); W, H = im.size
        area = rng.uniform(0.40, 0.70); o = objs[rng.randint(len(objs))]; ar = o.width / o.height
        h = int(np.clip(math.sqrt(area * W * H / ar), 0.3 * H, H)); w = int(np.clip(h * ar, 0.3 * W, W))
        x0 = rng.randint(0, W - w + 1); y0 = rng.randint(int(0.2 * (H - h)), H - h + 1)
        im.paste(o.resize((w, h), Image.BICUBIC), (x0, y0)); synth.append(im)

    # ---- knn_mask + fine (7x7) never-seen mask ----
    R3 = torch.arange(7) * 3 // 7                                                   # 7x7 location -> 3x3 cell row/col
    cell_of = (R3[:, None] * 3 + R3[None, :]).flatten()                             # [49]
    nb = net.nb                                                                      # [9,9] neighbouring cells
    dbc = net.db_cells.float()                                                       # [N,9,768] normalised

    @torch.no_grad()
    def fine_s1(f4, excluded=None):
        loc = F.normalize(f4.flatten(2).transpose(1, 2).float(), dim=-1)            # [B,49,768]
        s = torch.einsum("bld,nqd->blnq", loc, dbc)                                  # [B,49,N,9]
        s = s.masked_fill(~nb[cell_of][None, :, None, :], float("-inf"))
        if excluded is not None:
            s = s.masked_fill(excluded[:, None, :, None], float("-inf"))
        return s.amax(dim=(2, 3))                                                    # [B,49]

    @torch.no_grad()
    def run_knn(items):
        G, KP, F1 = [], [], []
        for i in range(0, len(items), 16):
            x = torch.stack([sub._prepare(p) for p in items[i:i + 16]]).float()
            f4 = bb.features(x); keep = net.keep_cells(f4); KP.append(keep.sum(1))
            a = (keep.float() @ net.area.flatten(1)).clamp(max=1).view(-1, 1, 7, 7)
            g = bb.classifier((f4 * a).sum((2, 3), keepdim=True) / a.sum((2, 3), keepdim=True))
            G.append(F.normalize(g.float(), dim=1)); F1.append(fine_s1(f4))
        return torch.cat(G), torch.cat(KP).numpy(), torch.cat(F1).numpy()

    # fine floor: own photos, leave-station-out (whole image, own station excluded)
    with torch.no_grad():
        vals = []
        for i in own_idx:
            x = sub._prepare(load(db_paths[i]))[None].float()
            exc = torch.tensor(np.linalg.norm(xydb - xydb[i], axis=1) <= EXCL)[None]
            vals.append(fine_s1(bb.features(x), exc)[0].numpy())
    floor_fine = float(np.percentile(np.concatenate(vals), 5))
    gs, kept_s, fs = run_knn(synth); gq, kept_q, fq = run_knn([load(p) for p in sa_paths])
    sims_s = (gs @ net.db_feat.t()).numpy(); sims_q = (gq @ net.db_feat.t()).numpy()
    seen_s, seen_q = fs >= floor_fine, fq >= floor_fine                              # [n,49] fine seen masks
    print(f"fine floor {floor_fine:.3f}; synthetic gated {(kept_s <= GATE).sum()}", flush=True)

    # ---- matchers ----
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lm = types.ModuleType("lv"); exec(compile(LOFTR_SRC, "lv", "exec"), lm.__dict__)
    lf = lm.LoFTR(pretrained=None); lf.load_state_dict(torch.load(CKPT, map_location="cpu")["state_dict"])
    lf = lf.eval().to(dev)
    sift = cv2.SIFT_create(nfeatures=2000); bf = cv2.BFMatcher(cv2.NORM_L2)

    def grey(im, long):
        g = im.convert("L"); s = long / max(g.size)
        g = g.resize((max(8, round(g.size[0] * s)), max(8, round(g.size[1] * s))), Image.BICUBIC)
        return np.asarray(g, dtype=np.uint8)

    def fmat(p1, p2):
        if len(p1) < 8:
            return 0
        cv2.setRNGSeed(0)
        _, m = cv2.findFundamentalMat(p1.astype(np.float32), p2.astype(np.float32), cv2.FM_RANSAC, 1.5, 0.999, 5000)
        return 0 if m is None else int(m.sum())

    lf_cache, sift_cache = {}, {}
    T = lambda g: torch.from_numpy(g.astype(np.float32) / 255.0)[None, None].to(dev)

    @torch.no_grad()
    def lf_pts(g, cands):
        fq_ = lf.extract_features(T(g)); out = []
        for c in cands:
            if c not in lf_cache:
                lf_cache[c] = lf.extract_features(T(grey(load(db_paths[c]), LONG)))
            o = lf({"features0": fq_, "features1": lf_cache[c]}); k = o["confidence"] >= 0.5
            out.append((o["keypoints0"][k].cpu().numpy(), o["keypoints1"][k].cpu().numpy()))
        return out

    def sift_kp(g):
        k, d = sift.detectAndCompute(g, None)
        if d is None or len(k) < 8:
            return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
        return np.float32([p.pt for p in k]), np.sqrt(d / (d.sum(1, keepdims=True) + 1e-7)).astype(np.float32)

    def sift_best(im, cands):
        q = sift_kp(grey(im, 512)); r = []
        for c in cands:
            if c not in sift_cache:
                sift_cache[c] = sift_kp(grey(load(db_paths[c]), 512))
            (pa, da), (pb, db_) = q, sift_cache[c]
            if len(da) < 8 or len(db_) < 8:
                r.append(0); continue
            good = [m[0] for m in bf.knnMatch(da, db_, k=2) if len(m) == 2 and m[0].distance < 0.8 * m[1].distance]
            r.append(fmat(pa[[m.queryIdx for m in good]], pb[[m.trainIdx for m in good]]) if len(good) >= 8 else 0)
        return np.array(r)

    def in_seen(pts, seen, W, H, crop=None):
        """pts in grey-image pixels (of the crop if given) -> bool, inside a seen fine location of the full image."""
        if crop is not None:
            x0, y0, x1, y1, gw, gh = crop
            px = x0 + pts[:, 0] / gw * (x1 - x0); py = y0 + pts[:, 1] / gh * (y1 - y0)
        else:
            px, py = pts[:, 0] / W, pts[:, 1] / H
        ix = np.clip((px * 7).astype(int), 0, 6); iy = np.clip((py * 7).astype(int), 0, 6)
        return seen.reshape(7, 7)[iy, ix]

    def crop_box(seen):
        m = seen.reshape(7, 7); ys, xs = np.nonzero(m)
        if len(ys) == 0:
            return 0.0, 0.0, 1.0, 1.0
        return xs.min() / 7, ys.min() / 7, (xs.max() + 1) / 7, (ys.max() + 1) / 7

    def evaluate_query(im, seen, order):
        """inlier counts per candidate for V0, V1, V2, and SIFT counts."""
        cands = order[:K]
        g0 = grey(im, LONG); H, W = g0.shape
        pts = lf_pts(g0, cands)
        v0 = np.array([fmat(a, b) for a, b in pts])
        v1 = np.array([fmat(a[in_seen(a / [W, H], seen, 1, 1)], b[in_seen(a / [W, H], seen, 1, 1)]) for a, b in pts])
        x0, y0, x1, y1 = crop_box(seen)
        ci = im.crop((int(x0 * im.width), int(y0 * im.height), int(x1 * im.width), int(y1 * im.height)))
        g2 = grey(ci, LONG); gh, gw = g2.shape
        pts2 = lf_pts(g2, cands)
        sel = lambda a: in_seen(a, seen, 1, 1, crop=(x0, y0, x1, y1, gw, gh))
        v2 = np.array([fmat(a[sel(a)], b[sel(a)]) for a, b in pts2])
        return v0, v1, v2, sift_best(im, cands)

    def knnA(srow, order):
        top = order[:K_KNN]; w = np.exp((srow[top] - srow[top].max()) / T_KNN); w /= w.sum()
        return w @ xydb[top]

    t0 = time.time(); SY = []
    for j, i in enumerate(own_idx):
        if kept_s[j] > GATE:
            continue
        d = np.linalg.norm(xydb - xydb[i], axis=1)
        order = np.argsort(-np.where(d <= EXCL, -np.inf, sims_s[j]))
        SY.append((xydb[i], knnA(sims_s[j], order), order[:K], *evaluate_query(synth[j], seen_s[j], order)))
        print(f"  synthetic {len(SY)}  {time.time() - t0:.0f} s", flush=True)
    SQ = []
    for i in range(len(sa)):
        order = np.argsort(-sims_q[i]); im = load(sa_paths[i])
        if kept_q[i] <= GATE:
            SQ.append((xyq[i], knnA(sims_q[i], order), order[:K], *evaluate_query(im, seen_q[i], order)))
        else:
            SQ.append((xyq[i], knnA(sims_q[i], order), order[:K], None, None, None, sift_best(im, order[:K])))
        print(f"  sample {i + 1}/10", flush=True)

    def pos(row, var, m):
        true, A, c, v0, v1, v2, vs = row
        if var == "V3" and vs.max() >= SIFT_M:
            return xydb[c[int(np.argmax(vs))]]
        v = {"V0": v0, "V1": v1, "V2": v2, "V3": v2}[var]
        if v is None or v.max() < m:
            return A
        return xydb[c[int(np.argmax(v))]]

    L = [f"fine never-seen floor (7x7 locations, own photos LSO p5) = {floor_fine:.3f}; synthetic gated {len(SY)}/{N_OWN}",
         f"knn_mask alone on gated synthetic: mean {np.mean([np.linalg.norm(r[1] - r[0]) for r in SY]):.2f} m", ""]
    chosen = {}
    for var in ("V0", "V1", "V2", "V3"):
        grid = {m: np.mean([np.linalg.norm(pos(r, var, m) - r[0]) for r in SY]) for m in MS}
        chosen[var] = min(grid, key=grid.get)
        L.append(f"{var}: synthetic mean by m " + "  ".join(f"{m}:{grid[m]:.2f}" for m in MS) + f"   -> m = {chosen[var]}")
    L += ["", "=== 10 course samples (each variant with its own m) ===",
          "file          kept   A    " + "  ".join(f"{v:>6s}" for v in chosen) + "   | LoFTR best inliers V0/V1/V2 | SIFT best"]
    errs = {v: [] for v in chosen}; eA = []
    for i, (row, f) in enumerate(zip(SQ, sa.file_name)):
        e = {v: float(np.linalg.norm(pos(row, v, chosen[v]) - row[0])) for v in chosen}
        for v in chosen:
            errs[v].append(e[v])
        a = float(np.linalg.norm(row[1] - row[0])); eA.append(a)
        lfb = "/".join(str(int(x.max())) for x in row[3:6]) if row[3] is not None else "not gated"
        L.append(f"{f:13s} {kept_q[i]:4d} {a:6.1f} " + "  ".join(f"{e[v]:6.1f}" for v in chosen)
                 + f"   | {lfb:>12s} | {int(row[6].max())}")
    L.append(f"{'mean':13s}      {np.mean(eA):6.2f} " + "  ".join(f"{np.mean(errs[v]):6.2f}" for v in chosen))
    L.append("\nCaveat: 10 test images only, 8 from one spot. Synthetic photos are 384x512 (crop gains less there than on "
             "full-resolution test photos) and do not simulate the season change.")
    out = "\n".join(L); print(out)
    (HERE / "loftr_v2_experiments_out.txt").write_text(out + "\n", encoding="utf-8")
    (ROOT / "report_materials" / "results" / "loftr_v2_experiments_out.txt").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
