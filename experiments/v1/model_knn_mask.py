"""Img2GPS submission: D_all ConvNeXt-Tiny + test-time rejection of never-seen cells + nearest-photo retrieval.

At test time the 7x7 feature map is cut into 3x3 cells. Each cell is compared with the 3x3 cells of all
1080 own photos (neighbouring positions only); if its best similarity s1 is below `floor` (the 5th
percentile of s1 for our own photos, leave-station-out) it is treated as never seen and its area is
removed. The remaining area is averaged into one whole-image descriptor, which is matched as below.

The network is exactly D_all (trained on all 1080 own photos). Instead of averaging 40 region centres,
predict() finds the k own photos whose 768-d feature is most similar (cosine) to the test image and
returns their softmax-weighted (temperature T) mean position. The 1080 photo features and positions are
stored as buffers in model.pt. Written by v1/build_knn_mask_submission.py (CONFIG filled in there).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable, List, Sequence

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch import nn
from torchvision import models, transforms

# >>> CONFIG (filled in automatically by build_knn_mask_submission.py) >>>
CONFIG = {'backbone': 'convnext_tiny', 'origin': [0.0, 0.0], 'scale_m': 50.0, 'centers_m': [[0.0, 0.0]],
          'db_size': 1, 'k': 5, 'T': 0.05, 'grid': [3, 3], 'floor': 0.0, 'min_keep': 2}
# <<< CONFIG <<<

R_EARTH = 6371000.0
IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]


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
    """[R*C, n, n] 0/1: the feature-map area adaptive_avg_pool2d uses for each cell."""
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


class GeoKNNMask(nn.Module):
    """backbone -> reject never-seen cells -> masked whole-image descriptor -> retrieval over stored photos."""

    def __init__(self, cfg: dict, pretrained: bool = False) -> None:
        super().__init__()
        self.backbone, dim = build_backbone(cfg["backbone"], pretrained)
        c = torch.tensor(cfg["centers_m"], dtype=torch.float32).reshape(-1, 2) / cfg["scale_m"]
        self.register_buffer("centers", c)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(dim, c.shape[0]))
        R, C = cfg["grid"]
        n = int(cfg["db_size"])
        self.register_buffer("db_feat", torch.zeros(n, dim))                        # whole-image, L2-normalised
        self.register_buffer("db_xy", torch.zeros(n, 2))                            # positions / scale_m
        self.register_buffer("db_cells", torch.zeros(n, R * C, dim, dtype=torch.float16))  # cells, L2-normalised
        self.register_buffer("area", _cell_area(R, C, 7), persistent=False)
        self.register_buffer("nb", _neighbour_mask(R, C), persistent=False)
        self.grid, self.k, self.T = (R, C), int(cfg["k"]), float(cfg["T"])
        self.floor, self.min_keep = float(cfg["floor"]), int(cfg["min_keep"])

    def keep_cells(self, f4: torch.Tensor) -> torch.Tensor:
        """f4 [B,dim,7,7] -> keep [B,P] bool."""
        B, P = f4.shape[0], self.grid[0] * self.grid[1]
        q = F.normalize(F.adaptive_avg_pool2d(f4, self.grid).flatten(2).transpose(1, 2).float(), dim=-1)  # [B,P,dim]
        db = self.db_cells.float()                                                  # [N,P,dim]
        s = torch.einsum("bpd,nqd->bpnq", q, db)                                    # [B,P,N,P]
        s = s.masked_fill(~self.nb[None, :, None, :], float("-inf"))
        s1 = s.amax(dim=(2, 3))                                                     # [B,P]
        keep = s1 >= self.floor
        top = s1.topk(min(self.min_keep, P), dim=1).indices
        keep.scatter_(1, top, True)                                                 # always keep the best cells
        return keep

    def forward(self, x: torch.Tensor):
        f4 = self.backbone.features(x)                                              # [B,dim,7,7]
        keep = self.keep_cells(f4)
        a = (keep.float() @ self.area.flatten(1)).clamp(max=1).view(-1, 1, 7, 7)
        pooled = (f4 * a).sum((2, 3), keepdim=True) / a.sum((2, 3), keepdim=True)
        g = self.backbone.classifier(pooled)
        f = F.normalize(g.float(), dim=1)
        s = f @ self.db_feat.t()
        top, idx = s.topk(min(self.k, s.shape[1]), dim=1)
        w = torch.softmax((top - top[:, :1]) / self.T, dim=1)
        pos = (w.unsqueeze(-1) * self.db_xy[idx]).sum(1)
        return pos, self.head(g)


class Model(nn.Module):
    def __init__(self, weights_path: str | Path | None = None, *args, **kwargs) -> None:
        super().__init__()
        self.cfg = CONFIG
        self.model = GeoKNNMask(CONFIG, pretrained=False)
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

    @torch.no_grad()
    def predict(self, batch: Iterable[Any]) -> List[Any]:
        x = torch.stack([self._prepare(s) for s in batch]).float()
        pos = self.model(x)[0]
        return self.to_latlon(pos).tolist()


def get_model() -> Model:
    return Model()
