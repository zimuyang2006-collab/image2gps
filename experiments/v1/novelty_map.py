"""Step 1 of the "regions never seen" idea (PatchCore-style, no learning, default parameters).

Memory bank = locally aware mid-level features of the 1080 own photos (D_all stage2 28x28 + stage3 14x14,
both brought to 14x14, each averaged over its 3x3 neighbourhood, concatenated: 576-d per location).
Novelty of a test location = Euclidean distance to its nearest neighbour in the bank (PatchCore, Roth et al. 2022).
"Normal" reference = the same distance for 100 own photos with their own station (2.5 m) removed from the bank.
Output: heat maps for the 10 course samples (red = never seen), contour = above the normal 99th percentile,
saved to report_materials/figures/novelty_map/. Nothing is trained or modified.
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe novelty_map.py
"""
import importlib.util, math, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUN = HERE / "runs" / "D_all"
DB_CSV, SAMP = ROOT / "dataset_all" / "train.csv", ROOT / "5190 final template" / "train"
OUT = ROOT / "report_materials" / "figures" / "novelty_map"
R_EARTH, EXCL, N_NORMAL, G = 6371000.0, 2.5, 100, 14


def main():
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from PIL import Image, ImageOps, ImageDraw

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = importlib.util.spec_from_file_location("dall_model", RUN / "model.py")
    mod = importlib.util.module_from_spec(spec); sys.modules["dall_model"] = mod; spec.loader.exec_module(mod)
    m = mod.Model(RUN / "model.pt").eval(); m.model.to(dev)
    bb, (lat0, lon0) = m.model.backbone, m.cfg["origin"]

    @torch.no_grad()
    def local_feats(paths):
        out = []
        for i in range(0, len(paths), 32):
            x = torch.stack([m._prepare(p) for p in paths[i:i + 32]]).float().to(dev)
            f2 = bb.features[:4](x)                      # [B,192,28,28]
            f3 = bb.features[4:6](f2)                    # [B,384,14,14]
            f2 = F.adaptive_avg_pool2d(f2, G)            # -> 14x14
            f = torch.cat([f2, f3], 1)
            f = F.avg_pool2d(f, 3, stride=1, padding=1, count_include_pad=False)   # 3x3 neighbourhood
            out.append(f.flatten(2).transpose(1, 2).half())                      # [B,196,576]
            print(f"  {min(i + 32, len(paths))}/{len(paths)}", end="\r")
        print()
        return torch.cat(out)                            # [N,196,576] on dev

    @torch.no_grad()
    def nn_dist(q, bank, owner, excluded=None, chunk=8192):
        """q [M,C], bank [K,C] -> min Euclidean distance per query, skipping bank rows whose owner image is excluded."""
        best = torch.full((q.shape[0],), float("inf"), device=dev)
        for j in range(0, bank.shape[0], chunk):
            b = bank[j:j + chunk].float()
            d = torch.cdist(q.float(), b)
            if excluded is not None:
                d[:, excluded[owner[j:j + chunk]]] = float("inf")
            best = torch.minimum(best, d.min(1).values)
        return best

    db = pd.read_csv(DB_CSV); sa = pd.read_csv(SAMP / "metadata.csv")
    print("memory bank (1080 photos)"); Fdb = local_feats([DB_CSV.parent / f for f in db.file_name])
    N = Fdb.shape[0]
    bank = Fdb.reshape(-1, Fdb.shape[-1]); owner = torch.arange(N, device=dev).repeat_interleave(G * G)
    xy = np.stack([R_EARTH * np.radians(db.Longitude - lon0) * math.cos(math.radians(lat0)),
                   R_EARTH * np.radians(db.Latitude - lat0)], 1)

    print("normal reference (100 own photos, own station removed)")
    rng = np.random.RandomState(0); norm_idx = rng.choice(N, N_NORMAL, replace=False)
    normal = []
    for k, i in enumerate(norm_idx):
        exc = torch.tensor(np.linalg.norm(xy - xy[i], axis=1) <= EXCL, device=dev)
        normal.append(nn_dist(Fdb[i].float(), bank, owner, exc).cpu())
        print(f"  {k + 1}/{N_NORMAL}", end="\r")
    print()
    normal = torch.cat(normal).numpy()
    p50, p95, p99 = np.percentile(normal, [50, 95, 99])

    print("samples (10)"); Fq = local_feats([SAMP / f for f in sa.file_name])
    OUT.mkdir(parents=True, exist_ok=True)
    lines = [f"normal own-photo locations: p50={p50:.2f}  p95={p95:.2f}  p99={p99:.2f}",
             "sample          share of locations above normal p95 / p99   (max novelty)"]
    for i, f in enumerate(sa.file_name):
        s = nn_dist(Fq[i].float(), bank, owner).cpu().numpy().reshape(G, G)
        lines.append(f"{f:14s}  {np.mean(s > p95):6.2f} / {np.mean(s > p99):6.2f}        ({s.max():.2f})")
        img = ImageOps.exif_transpose(Image.open(SAMP / f)).convert("RGB").resize((336, 448))
        z = np.clip((s - p50) / (p99 - p50 + 1e-9), 0, 1)                     # 0 = typical, 1 = beyond p99
        heat = Image.fromarray((z * 255).astype(np.uint8)).resize((336, 448), Image.BILINEAR)
        h = np.asarray(heat).astype(np.float32) / 255
        base = np.asarray(img).astype(np.float32)
        red = np.zeros_like(base); red[..., 0] = 255
        over = (base * (1 - 0.6 * h[..., None]) + red * 0.6 * h[..., None]).astype(np.uint8)
        mask = Image.fromarray(((s > p99) * 255).astype(np.uint8)).resize((336, 448), Image.NEAREST)
        mk = np.asarray(mask) > 0
        edge = mk ^ np.pad(mk, 1, mode="edge")[1:-1, 2:] | mk ^ np.pad(mk, 1, mode="edge")[2:, 1:-1]
        over[edge] = [255, 255, 0]
        canvas = Image.new("RGB", (2 * 336 + 8, 448 + 22), "white")
        canvas.paste(img, (0, 22)); canvas.paste(Image.fromarray(over), (344, 22))
        ImageDraw.Draw(canvas).text((4, 4), f"{f}  left: original (2024)   right: red = never seen in our 1080 photos, yellow line = above normal p99", fill="black")
        canvas.save(OUT / f"{Path(f).stem}.jpg", quality=88)
    out = "\n".join(lines); print(out)
    (OUT / "novelty_map_out.txt").write_text(out + "\n", encoding="utf-8")
    print("pictures in", OUT)


if __name__ == "__main__":
    main()
