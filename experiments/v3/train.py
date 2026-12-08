"""Train an Img2GPS model and write a ready-to-submit run folder.

Examples (run from the v1 folder):
  python train.py --backbone resnet18 --head reg --out runs/r18_reg
  python train.py --backbone convnext_tiny --head cls --K 40 --out runs/cnxt_cls
Each run folder gets: model.pt (best epoch), model.py (CONFIG filled in), preprocess.py, log.csv.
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

import model as M

HERE = Path(__file__).resolve().parent


def to_local_m(lat, lon, lat0, lon0):
    x = np.radians(np.asarray(lon) - lon0) * M.R_EARTH * math.cos(math.radians(lat0))
    y = np.radians(np.asarray(lat) - lat0) * M.R_EARTH
    return np.stack([x, y], 1).astype(np.float32)


def rotation_homography(img: np.ndarray, max_yaw: float, max_pitch: float, max_roll: float, f35: float = 26.0):
    """Synthesise a slightly rotated view (camera turns, does not move): H = K R K^-1, exact for any depth."""
    h, w = img.shape[:2]
    f = f35 * math.hypot(w, h) / 43.27  # 35 mm-equivalent focal length -> pixels
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    y, p, r = np.radians([random.uniform(-max_yaw, max_yaw), random.uniform(-max_pitch, max_pitch),
                          random.uniform(-max_roll, max_roll)])
    Ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    Rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    H = K @ (Rz @ Rx @ Ry) @ np.linalg.inv(K)
    return cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                               borderValue=(124, 116, 104))  # ImageNet mean colour -> 0 after Normalize


def veg_recolor(img: np.ndarray) -> np.ndarray:
    """Season change: move the hue of saturated yellow-to-green pixels (foliage, grass) to a random season colour.
    OpenCV hue scale 0-179; red brick (hue < 22) is not touched."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    h = hsv[..., 0].astype(np.int16)
    m = (h >= 22) & (h <= 90) & (hsv[..., 1] >= 60) & (hsv[..., 2] >= 40)
    if m.mean() < 0.01:
        return img
    delta = random.uniform(18, 55) - float(np.median(h[m]))       # target: yellow ... mid green
    h[m] = np.clip(h[m] + delta, 0, 179)
    hsv[..., 0] = h.astype(np.uint8)
    g = m & (h >= 35)                                             # pixels that became green: no neon green
    if g.any():
        hsv[..., 1][g] = np.minimum(hsv[..., 1][g] * 0.8, 150).astype(np.uint8)
        hsv[..., 2][g] = np.minimum(hsv[..., 2][g] * 0.8, 180).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def paste_occluder(img: np.ndarray, src: np.ndarray) -> np.ndarray:
    """Occlusion: paste a random rectangle cut from ANOTHER training photo (10-35 % of the area, aspect 0.5-2)."""
    H, W = img.shape[:2]
    area = random.uniform(0.10, 0.35) * H * W
    ar = math.exp(random.uniform(math.log(0.5), math.log(2.0)))
    h = min(H, max(8, int(round(math.sqrt(area * ar)))))
    w = min(W, max(8, int(round(math.sqrt(area / ar)))))
    sh, sw = src.shape[:2]
    ch, cw = min(sh, int(round(h * sh / H))), min(sw, int(round(w * sw / W)))
    y0, x0 = random.randint(0, sh - ch), random.randint(0, sw - cw)
    patch = cv2.resize(np.ascontiguousarray(src[y0:y0 + ch, x0:x0 + cw]), (w, h), interpolation=cv2.INTER_LINEAR)
    out = img.copy()
    y, x = random.randint(0, H - h), random.randint(0, W - w)
    out[y:y + h, x:x + w] = patch
    return out


class GeoDS(Dataset):
    def __init__(self, csv_path: Path, origin, train: bool, aug: bool, veg_p: float = 0.0, occ_p: float = 0.0):
        df = pd.read_csv(csv_path)
        self.imgs = []
        for f in df.file_name:
            im = Image.open(csv_path.parent / f)
            self.imgs.append(np.array(ImageOps.exif_transpose(im).convert("RGB")))
        self.xy = to_local_m(df.Latitude.values, df.Longitude.values, *origin)
        self.train, self.aug = train, aug
        self.veg_p, self.occ_p = veg_p, occ_p
        norm = [transforms.ToTensor(), transforms.Normalize(M.IMAGE_MEAN, M.IMAGE_STD)]
        self.tf_eval = transforms.Compose([transforms.Resize((224, 224))] + norm)
        self.tf_train = transforms.Compose([
            transforms.RandomResizedCrop((224, 224), scale=(0.75, 1.0), ratio=(0.65, 0.85)),
            transforms.ColorJitter(0.4, 0.4, 0.4, 0.05),
            transforms.RandomGrayscale(0.2),
            transforms.RandomApply([transforms.GaussianBlur(5, (0.1, 1.5))], p=0.2),
        ] + norm + [transforms.RandomErasing(p=0.3, scale=(0.02, 0.12))])

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        img = self.imgs[i]
        if self.train and self.aug:
            if random.random() < 0.8:
                img = rotation_homography(img, 8, 5, 3)
            if random.random() < self.veg_p:
                img = veg_recolor(img)
            if random.random() < self.occ_p:
                img = paste_occluder(img, self.imgs[random.randrange(len(self.imgs))])
            x = self.tf_train(Image.fromarray(img))  # no horizontal flip: left/right layout matters
        else:
            x = self.tf_eval(Image.fromarray(img))
        return x, torch.from_numpy(self.xy[i])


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
    ap.add_argument("--backbone", default="resnet18")
    ap.add_argument("--head", choices=["reg", "cls"], default="reg")
    ap.add_argument("--K", type=int, default=40, help="number of location regions for --head cls")
    ap.add_argument("--sigma", type=float, default=10.0, help="soft-label width in metres (cls)")
    ap.add_argument("--lam", type=float, default=1.0, help="weight of distance loss on expected position (cls)")
    ap.add_argument("--output", choices=["mean", "median"], default="mean")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3, help="head lr; backbone gets lr/10")
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--veg-p", type=float, default=0.5, help="probability of vegetation recolour")
    ap.add_argument("--occ-p", type=float, default=0.5, help="probability of pasted occluder")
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
    tr = GeoDS(data / "train.csv", origin, True, not a.no_aug, a.veg_p, a.occ_p)
    va = GeoDS(data / "val.csv", origin, False, False)
    centers = kmeans_centers(tr.xy, a.K, a.seed) if a.head == "cls" else np.zeros((0, 2), np.float32)
    cfg = {"backbone": a.backbone, "head": a.head, "origin": [origin[0], origin[1]], "scale_m": S,
           "centers_m": [[round(float(u), 3), round(float(v), 3)] for u, v in centers], "output": a.output}

    net = M.GeoNet(cfg, pretrained=True).to(dev)
    opt = torch.optim.AdamW([{"params": net.backbone.parameters(), "lr": a.lr / 10},
                             {"params": net.head.parameters(), "lr": a.lr}], weight_decay=a.wd)
    dl = DataLoader(tr, batch_size=a.bs, shuffle=True, num_workers=a.workers, drop_last=True)
    dv = DataLoader(va, batch_size=64, shuffle=False, num_workers=a.workers)
    total = a.epochs * len(dl); warm = len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    cen = net.centers  # normalised

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.csv", "w", newline=""); lw = csv.writer(log)
    lw.writerow(["epoch", "train_loss", "val_mean_m", "val_median_m", "val_mean_m_median_output", "sec"])
    best = 1e9
    print(f"device={dev} train={len(tr)} val={len(va)} cfg={ {k: v for k, v in cfg.items() if k != 'centers_m'} } K={len(centers)}")
    for ep in range(1, a.epochs + 1):
        t0 = time.time(); net.train(); tl = 0.0
        for x, y in dl:
            x, y = x.to(dev, non_blocking=True), (y / S).to(dev)
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                pos, logits = net(x)
            pos = pos.float()
            dist = torch.sqrt(((pos - y) * S).pow(2).sum(1) + 1.0)  # metres, smooth near 0, linear for outliers
            if a.head == "reg":
                loss = dist.mean() / S
            else:
                d2 = torch.cdist(y, cen).pow(2) * S * S
                q = torch.softmax(-d2 / (2 * a.sigma ** 2), 1)  # distance-smoothed soft labels
                ce = -(q * F.log_softmax(logits.float(), 1)).sum(1).mean()
                loss = ce + a.lam * dist.mean() / S
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item()
        net.eval(); errs, errs_med = [], []
        with torch.no_grad():
            for x, y in dv:
                pos, logits = net(x.to(dev)); pos = pos.float().cpu()
                errs.append(((pos - y / S) * S).norm(dim=1))
                if a.head == "cls":
                    pm = M.weighted_geometric_median(cen.cpu(), logits.float().softmax(-1).cpu(), pos)
                    errs_med.append(((pm - y / S) * S).norm(dim=1))
        e = torch.cat(errs); em = torch.cat(errs_med).mean().item() if errs_med else float("nan")
        score = em if (a.head == "cls" and a.output == "median") else e.mean().item()
        lw.writerow([ep, round(tl / len(dl), 4), round(e.mean().item(), 2), round(e.median().item(), 2), round(em, 2),
                     round(time.time() - t0, 1)]); log.flush()
        tag = ""
        if score < best:
            best = score; tag = "  <- best, saved"
            torch.save(net.state_dict(), out / "model.pt")
        print(f"ep {ep:3d} loss {tl/len(dl):.4f} val mean {e.mean():6.2f} m  median {e.median():6.2f} m"
              + (f"  (median-output {em:6.2f} m)" if a.head == "cls" else "") + f"  {time.time()-t0:5.1f}s{tag}", flush=True)
    write_run_model_py(cfg, out / "model.py")
    shutil.copy(HERE / "preprocess.py", out / "preprocess.py")
    print(f"best val mean error {best:.2f} m -> {out}")


if __name__ == "__main__":
    main()
