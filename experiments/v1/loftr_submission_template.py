"""Img2GPS submission "loftr": submission_knn_mask + LoFTR check only for photos with several never-seen cells.

predict():
  1. knn_mask (unchanged): D_all ConvNeXt-Tiny; the 7x7 feature map is cut into 3x3 cells, cells whose best
     similarity to our 1080 own photos is below `floor` are "never seen" and removed; the rest gives a whole-image
     descriptor -> top-10 own photos -> softmax-weighted mean position A.
  2. Only if at most `gate_max_kept` of the 9 cells were kept (>= 4 never-seen cells: new trailer, fence, ...):
     LoFTR (outdoor weights, vendored below, torch only) matches the test photo with each of the top-`shortlist`
     own photos (grey, long edge `loftr_long`); score = fundamental-matrix RANSAC inliers (1.5 px) of matches with
     confidence >= 0.5. If the best photo has >= `loftr_min_inliers`, its position is returned, otherwise A.
The own photos are stored in model.pt as grey JPEG bytes; their LoFTR features are computed when first needed and
cached. Inputs come from this folder's preprocess.py ({"image": 224 tensor, "grey": grey image, long edge
`loftr_long`}). Parameters: shortlist / loftr_long / loftr_min_inliers chosen on own photos (v1/loftr_only.py);
gate fixed in advance (>= 4 never-seen cells). Built by v1/build_loftr_submission.py.
"""
from __future__ import annotations

import io
import math
import os
import types
from pathlib import Path
from typing import Any, Iterable, List, Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch import nn
from torchvision import models, transforms

# >>> CONFIG (filled in by v1/build_loftr_submission.py) >>>
CONFIG = None
# <<< CONFIG <<<

R_EARTH = 6371000.0
IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]

LOFTR_SRC = None  # <<LOFTR_SRC>>


def _loftr_module():
    m = types.ModuleType("loftr_vendor")
    exec(compile(LOFTR_SRC, "loftr_vendor", "exec"), m.__dict__)
    return m


def build_backbone(name: str, pretrained: bool):
    """torchvision model with its final classification Linear replaced by Identity."""
    net = models.get_model(name, weights="DEFAULT" if pretrained else None)
    found = None
    for _, module in net.named_modules():
        for cname, child in module.named_children():
            if isinstance(child, nn.Linear):
                found = (module, cname, child)
    parent, attr, lin = found
    setattr(parent, attr, nn.Identity())
    return net, lin.in_features


def _cell_area(R: int, C: int, n: int) -> torch.Tensor:
    a = torch.zeros(R * C, n, n)
    for r in range(R):
        r0, r1 = (r * n) // R, -(-((r + 1) * n) // R)
        for c in range(C):
            c0, c1 = (c * n) // C, -(-((c + 1) * n) // C)
            a[r * C + c, r0:r1, c0:c1] = 1
    return a


def _neighbour_mask(R: int, C: int) -> torch.Tensor:
    idx = torch.arange(R * C)
    r, c = idx // C, idx % C
    return ((r[:, None] - r[None]).abs() <= 1) & ((c[:, None] - c[None]).abs() <= 1)


class GeoKNNMaskLoFTR(nn.Module):
    def __init__(self, cfg: dict, pretrained: bool = False) -> None:
        super().__init__()
        self.backbone, dim = build_backbone(cfg["backbone"], pretrained)
        c = torch.tensor(cfg["centers_m"], dtype=torch.float32).reshape(-1, 2) / cfg["scale_m"]
        self.register_buffer("centers", c)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(dim, c.shape[0]))
        R, C = cfg["grid"]
        n = int(cfg["db_size"])
        self.register_buffer("db_feat", torch.zeros(n, dim))
        self.register_buffer("db_xy", torch.zeros(n, 2))
        self.register_buffer("db_cells", torch.zeros(n, R * C, dim, dtype=torch.float16))
        self.register_buffer("area", _cell_area(R, C, 7), persistent=False)
        self.register_buffer("nb", _neighbour_mask(R, C), persistent=False)
        self.grid, self.k, self.T = (R, C), int(cfg["k"]), float(cfg["T"])
        self.floor, self.min_keep = float(cfg["floor"]), int(cfg["min_keep"])
        self.loftr = _loftr_module().LoFTR(pretrained=None)
        self.register_buffer("db_jpeg", torch.zeros(int(cfg["jpeg_bytes"]), dtype=torch.uint8))
        self.register_buffer("db_jpeg_off", torch.zeros(n + 1, dtype=torch.int64))

    def keep_cells(self, f4: torch.Tensor) -> torch.Tensor:
        B, P = f4.shape[0], self.grid[0] * self.grid[1]
        q = F.normalize(F.adaptive_avg_pool2d(f4, self.grid).flatten(2).transpose(1, 2).float(), dim=-1)
        db = self.db_cells.float()
        s = torch.einsum("bpd,nqd->bpnq", q, db)
        s = s.masked_fill(~self.nb[None, :, None, :], float("-inf"))
        s1 = s.amax(dim=(2, 3))
        keep = s1 >= self.floor
        top = s1.topk(min(self.min_keep, P), dim=1).indices
        keep.scatter_(1, top, True)
        return keep

    def forward(self, x: torch.Tensor):
        f4 = self.backbone.features(x)
        keep = self.keep_cells(f4)
        a = (keep.float() @ self.area.flatten(1)).clamp(max=1).view(-1, 1, 7, 7)
        pooled = (f4 * a).sum((2, 3), keepdim=True) / a.sum((2, 3), keepdim=True)
        g = self.backbone.classifier(pooled)
        f = F.normalize(g.float(), dim=1)
        s = f @ self.db_feat.t()
        top, idx = s.topk(min(self.k, s.shape[1]), dim=1)
        w = torch.softmax((top - top[:, :1]) / self.T, dim=1)
        pos = (w.unsqueeze(-1) * self.db_xy[idx]).sum(1)
        return pos, keep.sum(1), s


class Model(nn.Module):
    def __init__(self, weights_path: str | Path | None = None, *args, **kwargs) -> None:
        super().__init__()
        self.cfg = CONFIG
        self.model = GeoKNNMaskLoFTR(CONFIG, pretrained=False)
        path = Path(weights_path) if weights_path else Path(__file__).with_name("model.pt")
        if path.exists():
            sd = torch.load(path, map_location="cpu")
            if isinstance(sd, dict) and "state_dict" in sd:
                sd = sd["state_dict"]
            self.model.load_state_dict(sd)
        self.model.eval()
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGE_MEAN, IMAGE_STD),
        ])
        self._db_lf = {}
        torch.set_num_threads(max(1, os.cpu_count() or 1))

    def eval(self):
        self.model.eval()
        return self

    def _prepare(self, sample: Any) -> torch.Tensor:
        if isinstance(sample, torch.Tensor):
            return sample
        if isinstance(sample, (str, Path)):
            sample = Image.open(sample)
        if isinstance(sample, Image.Image):
            return self.transform(ImageOps.exif_transpose(sample).convert("RGB"))
        if isinstance(sample, dict):
            return self._prepare(sample.get("image", sample.get("input")))
        if isinstance(sample, Sequence) and sample:
            return self._prepare(sample[0])
        raise TypeError(f"Unsupported sample type: {type(sample)}")

    def to_latlon(self, xy_norm: torch.Tensor) -> torch.Tensor:
        xy = xy_norm.double() * self.cfg["scale_m"]
        lat0, lon0 = self.cfg["origin"]
        lat = lat0 + torch.rad2deg(xy[:, 1] / R_EARTH)
        lon = lon0 + torch.rad2deg(xy[:, 0] / (R_EARTH * math.cos(math.radians(lat0))))
        return torch.stack([lat, lon], 1)

    # ---------------- LoFTR check ----------------
    def _grey(self, sample: Any):
        if isinstance(sample, dict) and sample.get("grey") is not None:
            return np.asarray(sample["grey"], dtype=np.uint8)
        if isinstance(sample, (str, Path)):
            sample = Image.open(sample)
        if isinstance(sample, Image.Image):
            g = ImageOps.exif_transpose(sample).convert("RGB").convert("L")
            s = self.cfg["loftr_long"] / max(g.size)
            if s < 1:
                g = g.resize((round(g.size[0] * s), round(g.size[1] * s)), Image.BICUBIC)
            return np.asarray(g, dtype=np.uint8)
        return None

    @staticmethod
    def _t(grey: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(grey.astype(np.float32) / 255.0)[None, None]

    def _db_features(self, i: int):
        if i not in self._db_lf:
            off = self.model.db_jpeg_off
            b = self.model.db_jpeg[int(off[i]):int(off[i + 1])].numpy().tobytes()
            g = np.asarray(Image.open(io.BytesIO(b)).convert("L"), dtype=np.uint8)
            self._db_lf[i] = self.model.loftr.extract_features(self._t(g))
        return self._db_lf[i]

    @staticmethod
    def _fmat(p0: np.ndarray, p1: np.ndarray) -> int:
        if len(p0) < 8:
            return 0
        cv2.setRNGSeed(0)
        _, m = cv2.findFundamentalMat(p0.astype(np.float32), p1.astype(np.float32), cv2.FM_RANSAC, 1.5, 0.999, 5000)
        return 0 if m is None else int(m.sum())

    def _inliers_batch(self, fq, cands: List[int]) -> List[int]:
        """LoFTR between the query features and every candidate, batched over candidates of the same size."""
        res = {}
        groups = {}
        missing = [c for c in cands if c not in self._db_lf]                 # extract new candidates in batches
        greys = {}
        for c in missing:
            off = self.model.db_jpeg_off
            b = self.model.db_jpeg[int(off[c]):int(off[c + 1])].numpy().tobytes()
            greys.setdefault(None, []).append((c, np.asarray(Image.open(io.BytesIO(b)).convert("L"), dtype=np.uint8)))
        by_shape = {}
        for c, g in greys.get(None, []):
            by_shape.setdefault(g.shape, []).append((c, g))
        for items in by_shape.values():
            for s in range(0, len(items), 16):
                part = items[s:s + 16]
                f = self.model.loftr.extract_features(torch.cat([self._t(g) for _, g in part]))
                for t, (c, _) in enumerate(part):
                    self._db_lf[c] = {k: v[t:t + 1] for k, v in f.items()}
        for c in cands:
            f = self._db_features(c)
            groups.setdefault(tuple(f["coarse"].shape[2:]) + tuple(f["fine"].shape[2:]), []).append(c)
        for cs in groups.values():
            for s in range(0, len(cs), 16):
                part = cs[s:s + 16]; n = len(part)
                f1 = {k: torch.cat([self._db_features(c)[k] for c in part]) for k in ("coarse", "fine")}
                f0 = {k: v.expand(n, *v.shape[1:]) for k, v in fq.items()}
                out = self.model.loftr({"features0": f0, "features1": f1})
                keep = out["confidence"] >= 0.5
                bi = out["batch_indexes"][keep].numpy()
                p0, p1 = out["keypoints0"][keep].numpy(), out["keypoints1"][keep].numpy()
                for t, c in enumerate(part):
                    sel = bi == t
                    res[c] = self._fmat(p0[sel], p1[sel])
        return [res[c] for c in cands]

    @torch.no_grad()
    def predict(self, batch: Iterable[Any]) -> List[Any]:
        batch = list(batch)
        x = torch.stack([self._prepare(s) for s in batch]).float()
        pos, kept, sims = self.model(x)
        pos = pos.clone()
        K = int(self.cfg["shortlist"])
        short = sims.topk(min(K, sims.shape[1]), dim=1).indices.tolist()
        for b, sample in enumerate(batch):
            if int(kept[b]) > int(self.cfg["gate_max_kept"]):
                continue                                          # scene looks familiar: keep the knn_mask answer
            grey = self._grey(sample)
            if grey is None:
                continue
            fq = self.model.loftr.extract_features(self._t(grey))
            inl = self._inliers_batch(fq, short[b])
            j = int(np.argmax(inl))                               # ties -> higher knn_mask similarity
            if inl[j] >= int(self.cfg["loftr_min_inliers"]):
                pos[b] = self.model.db_xy[short[b][j]]
        return self.to_latlon(pos).tolist()


def get_model() -> Model:
    return Model()
