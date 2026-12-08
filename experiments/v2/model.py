"""Img2GPS v2: four-layer model.

  Layer 1  frozen geometry   : ConvNeXt-Tiny stem + stage1 (ImageNet weights, never trained here)
  Layer 2  mid-level meaning : stage2 + stage3 (fine-tuned) + CRN-style spatial weight map w(x,y) in (0,1)
  Layer 3  layout            : 14x14 tokens + 2-D sinusoidal position code + small Transformer;
                               invalid (padded) tokens get -inf attention
  Layer 4  place             : K region logits + one offset per region;  position = sum_k p_k (c_k + o_k)

The same file is used for training (train.py imports it) and for the leaderboard.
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

# >>> CONFIG (filled in automatically by train.py) >>>
CONFIG = {'origin': [39.95159444, -75.19161944], 'scale_m': 50.0, 'centers_m': [[0.0, 0.0]],
          'dim': 256, 'layers': 2, 'heads': 4,
          'use_weightmap': True, 'use_transformer': True, 'use_offset': True}
# <<< CONFIG <<<

R_EARTH = 6371000.0
IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]
GRID = 14  # stage3 of a 224x224 input is 14x14 (stride 16)


def pos2d(h: int, w: int, d: int) -> torch.Tensor:
    """2-D sinusoidal position code [h*w, d]: first half encodes row, second half column."""
    assert d % 4 == 0
    q = d // 4
    freq = torch.exp(-math.log(10000.0) * torch.arange(q, dtype=torch.float32) / q)
    ys = torch.arange(h, dtype=torch.float32)[:, None] * freq[None]
    xs = torch.arange(w, dtype=torch.float32)[:, None] * freq[None]
    pe_y = torch.cat([ys.sin(), ys.cos()], -1)  # [h, 2q]
    pe_x = torch.cat([xs.sin(), xs.cos()], -1)  # [w, 2q]
    pe = torch.cat([pe_y[:, None, :].expand(h, w, 2 * q), pe_x[None, :, :].expand(h, w, 2 * q)], -1)
    return pe.reshape(h * w, 4 * q)


class WeightMap(nn.Module):
    """CRN-style contextual re-weighting: looks at stage2 (finer) + stage3 (coarser) features around each
    location (dilated depth-wise conv = neighbourhood context) and outputs one weight in (0,1) per location."""

    def __init__(self, c2: int, c3: int, hid: int = 64) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(1, c2 + c3)
        self.reduce = nn.Conv2d(c2 + c3, hid, 1)
        self.ctx = nn.Conv2d(hid, hid, 3, padding=2, dilation=2, groups=hid)
        self.out = nn.Conv2d(hid, 1, 1)
        nn.init.constant_(self.out.bias, 2.0)  # start near "keep everything" (sigmoid(2) = 0.88)

    def forward(self, f2: torch.Tensor, f3: torch.Tensor) -> torch.Tensor:
        z = F.gelu(self.reduce(self.norm(torch.cat([f2, f3], 1))))
        z = F.gelu(self.ctx(z))
        return torch.sigmoid(self.out(z))  # [B,1,H,W]


class FourLayerNet(nn.Module):
    def __init__(self, cfg: dict, pretrained: bool = False) -> None:
        super().__init__()
        self.cfg = cfg
        cn = models.convnext_tiny(weights="DEFAULT" if pretrained else None)
        f = cn.features  # [0]=stem [1]=stage1 [2]=down [3]=stage2 [4]=down [5]=stage3 [6]=down [7]=stage4
        self.stem, self.stage1 = f[0], f[1]
        self.down2, self.stage2 = f[2], f[3]
        self.down3, self.stage3 = f[4], f[5]
        del cn
        for p in list(self.stem.parameters()) + list(self.stage1.parameters()):
            p.requires_grad = False  # layer 1 is frozen

        d = cfg["dim"]
        c = torch.tensor(cfg["centers_m"], dtype=torch.float32).reshape(-1, 2) / cfg["scale_m"]
        self.register_buffer("centers", c)
        K = c.shape[0]

        self.wmap = WeightMap(192, 384) if cfg["use_weightmap"] else None
        self.proj = nn.Conv2d(384, d, 1)
        self.norm = nn.LayerNorm(d)
        if cfg["use_transformer"]:
            layer = nn.TransformerEncoderLayer(d, cfg["heads"], dim_feedforward=2 * d, dropout=0.1,
                                               activation="gelu", batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, cfg["layers"], norm=nn.LayerNorm(d), enable_nested_tensor=False)
        else:
            self.enc = None
        self.score = nn.Linear(d, 1)  # attention-pooling score per token
        self.drop = nn.Dropout(0.2)
        self.cls = nn.Linear(d, K)
        self.off = nn.Linear(d, 2 * K)
        nn.init.normal_(self.off.weight, std=1e-3)
        nn.init.zeros_(self.off.bias)

    def train(self, mode: bool = True):
        super().train(mode)
        self.stem.eval(); self.stage1.eval()  # frozen part always in eval mode (no stochastic depth)
        return self

    def forward(self, x: torch.Tensor, valid: torch.Tensor | None = None, aux: bool = False):
        """x [B,3,224,224]; valid [B,14,14] or [B,196] bool (False = padded / no image content)."""
        B = x.shape[0]
        with torch.no_grad():
            f1 = self.stage1(self.stem(x))
        f2 = self.stage2(self.down2(f1))      # [B,192,28,28]
        f3 = self.stage3(self.down3(f2))      # [B,384,14,14]
        H, W = f3.shape[-2:]
        if valid is None:
            valid = torch.ones(B, H * W, dtype=torch.bool, device=x.device)
        else:
            valid = valid.reshape(B, -1).bool()
        valid = valid | ~valid.any(1, keepdim=True)  # never mask every token

        if self.wmap is not None:
            w = self.wmap(F.avg_pool2d(f2, 2), f3) * valid.view(B, 1, H, W)
            t = f3 * w
        else:
            w = valid.view(B, 1, H, W).float()
            t = f3
        d = self.cfg["dim"]
        tok = self.norm(self.proj(t).flatten(2).transpose(1, 2))          # [B,N,d]
        tok = tok + pos2d(H, W, d).to(tok.device, tok.dtype)[None]
        if self.enc is not None:
            pad = None if bool(valid.all()) else ~valid
            tok = self.enc(tok, src_key_padding_mask=pad)

        s = self.score(tok).squeeze(-1).float()
        if self.wmap is not None:
            s = s + torch.log(w.flatten(1).float() + 1e-6)
        s = s.masked_fill(~valid, float("-inf"))
        a = s.softmax(1)                                                   # attention pooling over valid tokens
        z = self.drop((a.unsqueeze(-1) * tok.float()).sum(1))

        logits = self.cls(z).float()
        p = logits.softmax(-1)
        K = self.centers.shape[0]
        if self.cfg["use_offset"]:
            off = torch.tanh(self.off(z).float()).view(B, K, 2)           # +-1 unit = +-scale_m
            pos = p @ self.centers + (p.unsqueeze(-1) * off).sum(1)
        else:
            off = torch.zeros(B, K, 2, device=x.device)
            pos = p @ self.centers
        if aux:
            return pos, logits, off, {"w": w.view(B, H, W), "a": a.view(B, H, W), "p": p, "valid": valid.view(B, H, W)}
        return pos, logits, off


class Model(nn.Module):
    def __init__(self, weights_path: str | Path | None = None, *args, **kwargs) -> None:
        super().__init__()
        self.cfg = CONFIG
        self.model = FourLayerNet(CONFIG, pretrained=False)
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
