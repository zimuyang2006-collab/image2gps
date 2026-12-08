"""Img2GPS submission: D_all ConvNeXt-Tiny features + nearest-photo retrieval.

The network is exactly D_all (trained on all 1080 own photos). Instead of averaging 40 region centres,
predict() finds the k own photos whose 768-d feature is most similar (cosine) to the test image and
returns their softmax-weighted (temperature T) mean position. The 1080 photo features and positions are
stored as buffers in model.pt. Written by v1/build_knn_submission.py (CONFIG filled in there).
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

# >>> CONFIG (filled in automatically by build_knn_submission.py) >>>
CONFIG = {'backbone': 'convnext_tiny', 'origin': [0.0, 0.0], 'scale_m': 50.0, 'centers_m': [[0.0, 0.0]],
          'db_size': 1, 'k': 5, 'T': 0.05}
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


class GeoKNN(nn.Module):
    """backbone (+ unused region head kept for weight compatibility) -> retrieval over stored photos."""

    def __init__(self, cfg: dict, pretrained: bool = False) -> None:
        super().__init__()
        self.backbone, dim = build_backbone(cfg["backbone"], pretrained)
        c = torch.tensor(cfg["centers_m"], dtype=torch.float32).reshape(-1, 2) / cfg["scale_m"]
        self.register_buffer("centers", c)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(dim, c.shape[0]))
        self.register_buffer("db_feat", torch.zeros(int(cfg["db_size"]), dim))   # L2-normalised features
        self.register_buffer("db_xy", torch.zeros(int(cfg["db_size"]), 2))       # positions / scale_m
        self.k, self.T = int(cfg["k"]), float(cfg["T"])

    def forward(self, x: torch.Tensor):
        g = self.backbone(x)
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
        self.model = GeoKNN(CONFIG, pretrained=False)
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
