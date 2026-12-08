"""Train the v2 four-layer Img2GPS model and write a ready-to-submit run folder.

  python train.py --out runs\\v2_full
Ablations (one switch each):  --no-weightmap  --no-transformer  --no-offset  --no-mask
Each run folder gets: model.pt (best val epoch), model.py (CONFIG filled in), preprocess.py, log.csv.
"""
from __future__ import annotations

import argparse
import csv
import math
import random
import re
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
import torchvision.transforms.functional as TF

import model as M

HERE = Path(__file__).resolve().parent


def to_local_m(lat, lon, lat0, lon0):
    x = np.radians(np.asarray(lon) - lon0) * M.R_EARTH * math.cos(math.radians(lat0))
    y = np.radians(np.asarray(lat) - lat0) * M.R_EARTH
    return np.stack([x, y], 1).astype(np.float32)


def rotation_homography(img: np.ndarray, max_yaw: float, max_pitch: float, max_roll: float, f35: float = 26.0):
    """Slightly rotated view (camera turns, does not move): H = K R K^-1.
    Returns (image, alpha): alpha = 255 where the output has real image content, 0 where it is padding."""
    h, w = img.shape[:2]
    f = f35 * math.hypot(w, h) / 43.27
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    y, p, r = np.radians([random.uniform(-max_yaw, max_yaw), random.uniform(-max_pitch, max_pitch),
                          random.uniform(-max_roll, max_roll)])
    Ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    Rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    H = K @ (Rz @ Rx @ Ry) @ np.linalg.inv(K)
    rgba = np.dstack([img, np.full((h, w), 255, np.uint8)])
    out = cv2.warpPerspective(rgba, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                              borderValue=(124, 116, 104, 0))  # ImageNet mean colour, alpha 0
    return np.ascontiguousarray(out[..., :3]), np.ascontiguousarray(out[..., 3])


class GeoDS(Dataset):
    def __init__(self, csv_path: Path, origin, train: bool, aug: bool, yaw: float = 8.0, use_mask: bool = True):
        df = pd.read_csv(csv_path)
        self.imgs = []
        for f in df.file_name:
            im = Image.open(csv_path.parent / f)
            self.imgs.append(np.array(ImageOps.exif_transpose(im).convert("RGB")))
        self.xy = to_local_m(df.Latitude.values, df.Longitude.values, *origin)
        self.train, self.aug, self.yaw, self.use_mask = train, aug, yaw, use_mask
        norm = [transforms.ToTensor(), transforms.Normalize(M.IMAGE_MEAN, M.IMAGE_STD)]
        self.tf_eval = transforms.Compose([transforms.Resize((224, 224))] + norm)
        self.tf_color = transforms.Compose([
            transforms.ColorJitter(0.4, 0.4, 0.4, 0.05),
            transforms.RandomGrayscale(0.2),
            transforms.RandomApply([transforms.GaussianBlur(5, (0.1, 1.5))], p=0.2),
        ] + norm + [transforms.RandomErasing(p=0.3, scale=(0.02, 0.12))])

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        img, n = self.imgs[i], M.GRID
        if self.train and self.aug:
            alpha = np.full(img.shape[:2], 255, np.uint8)
            if random.random() < 0.8:
                img, alpha = rotation_homography(img, self.yaw, 5, 3)
            pil, al = Image.fromarray(img), Image.fromarray(alpha)
            ci, cj, ch, cw = transforms.RandomResizedCrop.get_params(pil, (0.75, 1.0), (0.65, 0.85))
            pil = TF.resized_crop(pil, ci, cj, ch, cw, [224, 224], interpolation=InterpolationMode.BILINEAR)
            al = TF.resized_crop(al, ci, cj, ch, cw, [224, 224], interpolation=InterpolationMode.NEAREST)
            x = self.tf_color(pil)  # no horizontal flip: left/right layout matters
            frac = F.avg_pool2d(torch.from_numpy(np.array(al)).float().div(255).view(1, 1, 224, 224), 224 // n)
            valid = (frac.view(-1) > 0.5) if self.use_mask else torch.ones(n * n, dtype=torch.bool)
        else:
            x = self.tf_eval(Image.fromarray(img))
            valid = torch.ones(n * n, dtype=torch.bool)
        return x, valid, torch.from_numpy(self.xy[i])


def kmeans_centers(xy: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    pts = np.unique(np.round(xy, 2), axis=0)  # one point per shooting station
    from sklearn.cluster import KMeans
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit(pts).cluster_centers_.astype(np.float32)


def write_run_model_py(cfg: dict, dst: Path):
    src = (HERE / "model.py").read_text(encoding="utf-8")
    block = "# >>> CONFIG (filled in automatically by train.py) >>>\nCONFIG = " + repr(cfg) + "\n# <<< CONFIG <<<"
    out = re.sub(r"# >>> CONFIG.*?# <<< CONFIG <<<", lambda _: block, src, flags=re.S)
    dst.write_text(out, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE.parent / "dataset"))
    ap.add_argument("--K", type=int, default=40, help="number of regions")
    ap.add_argument("--sigma", type=float, default=10.0, help="soft-label width in metres")
    ap.add_argument("--lam", type=float, default=1.0, help="weight of distance loss on final position")
    ap.add_argument("--lam-off", type=float, default=1.0, help="weight of per-region offset loss")
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--no-weightmap", action="store_true")
    ap.add_argument("--no-transformer", action="store_true")
    ap.add_argument("--no-offset", action="store_true")
    ap.add_argument("--no-mask", action="store_true", help="do not mask padded tokens (padding stays mean colour)")
    ap.add_argument("--yaw", type=float, default=8.0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4, help="lr of new layers (layer 2 weight map, 3, 4)")
    ap.add_argument("--lr-mid", type=float, default=1e-4, help="lr of fine-tuned ConvNeXt stage2+3")
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = Path(a.data)
    tr_df = pd.read_csv(data / "train.csv")
    origin = (float(tr_df.Latitude.median()), float(tr_df.Longitude.median()))
    S = 50.0
    tr = GeoDS(data / "train.csv", origin, True, not a.no_aug, a.yaw, not a.no_mask)
    va = GeoDS(data / "val.csv", origin, False, False)
    centers = kmeans_centers(tr.xy, a.K, a.seed)
    cfg = {"origin": [origin[0], origin[1]], "scale_m": S,
           "centers_m": [[round(float(u), 3), round(float(v), 3)] for u, v in centers],
           "dim": a.dim, "layers": a.layers, "heads": a.heads,
           "use_weightmap": not a.no_weightmap, "use_transformer": not a.no_transformer, "use_offset": not a.no_offset}

    net = M.FourLayerNet(cfg, pretrained=True).to(dev)
    mid = [p for m in (net.down2, net.stage2, net.down3, net.stage3) for p in m.parameters()]
    mid_ids = {id(p) for p in mid}
    new = [p for p in net.parameters() if p.requires_grad and id(p) not in mid_ids]
    opt = torch.optim.AdamW([{"params": mid, "lr": a.lr_mid}, {"params": new, "lr": a.lr}], weight_decay=a.wd)
    dl = DataLoader(tr, batch_size=a.bs, shuffle=True, num_workers=a.workers, drop_last=True)
    dv = DataLoader(va, batch_size=64, shuffle=False, num_workers=a.workers)
    total = a.epochs * len(dl); warm = len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    cen = net.centers  # normalised

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.csv", "w", newline=""); lw = csv.writer(log)
    lw.writerow(["epoch", "train_loss", "val_mean_m", "val_median_m", "val_conf", "sec"])
    best = 1e9
    print(f"device={dev} train={len(tr)} val={len(va)} K={len(centers)} "
          f"cfg={ {k: v for k, v in cfg.items() if k != 'centers_m'} } mask={not a.no_mask}", flush=True)
    for ep in range(1, a.epochs + 1):
        t0 = time.time(); net.train(); tl = 0.0
        for x, valid, y in dl:
            x, valid, y = x.to(dev, non_blocking=True), valid.to(dev), (y / S).to(dev)
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                pos, logits, off = net(x, valid)
            pos = pos.float()
            dist = torch.sqrt(((pos - y) * S).pow(2).sum(1) + 1.0)           # metres, smooth near 0
            d2 = torch.cdist(y, cen).pow(2) * S * S
            q = torch.softmax(-d2 / (2 * a.sigma ** 2), 1)                    # distance-smoothed soft labels
            ce = -(q * F.log_softmax(logits.float(), 1)).sum(1).mean()
            loss = ce + a.lam * dist.mean() / S
            if cfg["use_offset"]:
                tgt = y[:, None, :] - cen[None]                               # truth relative to every centre
                lo = F.smooth_l1_loss(off, tgt, beta=0.1, reduction="none").sum(-1)  # [B,K]
                loss = loss + a.lam_off * (q * lo).sum(1).mean()              # weighted by region relevance
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(mid + new, 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item()
        net.eval(); errs, conf = [], []
        with torch.no_grad():
            for x, valid, y in dv:
                pos, logits, _ = net(x.to(dev), valid.to(dev)); pos = pos.float().cpu()
                errs.append(((pos - y / S) * S).norm(dim=1))
                conf.append(logits.float().softmax(-1).max(-1).values.cpu())
        e = torch.cat(errs); c = torch.cat(conf).mean().item()
        lw.writerow([ep, round(tl / len(dl), 4), round(e.mean().item(), 2), round(e.median().item(), 2), round(c, 3),
                     round(time.time() - t0, 1)]); log.flush()
        tag = ""
        if e.mean().item() < best:
            best = e.mean().item(); tag = "  <- best, saved"
            torch.save(net.state_dict(), out / "model.pt")
        print(f"ep {ep:3d} loss {tl/len(dl):.4f} val mean {e.mean():6.2f} m  median {e.median():6.2f} m  "
              f"conf {c:.2f}  {time.time()-t0:5.1f}s{tag}", flush=True)
    write_run_model_py(cfg, out / "model.py")
    shutil.copy(HERE / "preprocess.py", out / "preprocess.py")
    print(f"best val mean error {best:.2f} m -> {out}")


if __name__ == "__main__":
    main()
