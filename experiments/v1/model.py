"""Img2GPS model (submission file).

The same file is used for training (train.py imports GeoNet from here) and for the
leaderboard. train.py writes a copy of this file into each run folder with CONFIG filled in.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable, List, Sequence

import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision import models, transforms

# >>> CONFIG (filled in automatically by train.py) >>>
CONFIG = {
    "backbone": "resnet18",
    "head": "reg",
    "origin": [39.95161944444445, -75.19162777777778],
    "scale_m": 50.0,
    "centers_m": [],
    "output": "mean",
}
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


class GeoNet(nn.Module):
    """backbone -> head. Works in normalised local metres (east, north) / scale_m."""

    def __init__(self, cfg: dict, pretrained: bool = False) -> None:
        super().__init__()
        self.head_type = cfg["head"]
        self.backbone, dim = build_backbone(cfg["backbone"], pretrained)
        c = torch.tensor(cfg["centers_m"], dtype=torch.float32).reshape(-1, 2) / cfg["scale_m"]
        self.register_buffer("centers", c)
        out = 2 if self.head_type == "reg" else c.shape[0]
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(dim, out))

    def forward(self, x: torch.Tensor):
        z = self.head(self.backbone(x))
        if self.head_type == "reg":
            return z, None
        return z.softmax(-1) @ self.centers, z  # expected position, logits


def weighted_geometric_median(points: torch.Tensor, w: torch.Tensor, init: torch.Tensor, iters: int = 30):
    """Weiszfeld: argmin_x sum_k w_k |x - p_k|, batched. points [K,2], w [B,K], init [B,2]."""
    x = init.clone()
    for _ in range(iters):
        d = torch.cdist(x[:, None], points[None].expand(x.shape[0], -1, -1))[:, 0].clamp_min(1e-6)
        a = w / d
        x = (a @ points) / a.sum(1, keepdim=True)
    return x


class Model(nn.Module):
    def __init__(self, weights_path: str | Path | None = None, *args, **kwargs) -> None:
        super().__init__()
        self.cfg = CONFIG
        self.model = GeoNet(CONFIG, pretrained=False)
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
        pos, logits = self.model(x)
        if self.cfg["head"] == "cls" and self.cfg.get("output") == "median":
            pos = weighted_geometric_median(self.model.centers, logits.softmax(-1), pos)
        return self.to_latlon(pos).tolist()


def get_model() -> Model:
    return Model()
