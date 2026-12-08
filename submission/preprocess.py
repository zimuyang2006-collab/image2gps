from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import pandas as pd
import torch
from PIL import Image, ImageOps
from torchvision import transforms

# v6.2-224: the ONLY model input is the 224 x 224 image (course rule); model.py derives everything else from it.
IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]
_TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGE_MEAN, IMAGE_STD),
])


def _locate_csv(path: Path) -> Path:
    if path.is_file():
        return path
    cands = sorted(path.glob("*.csv")) or sorted(path.rglob("*.csv"))
    if not cands:
        raise FileNotFoundError(f"No CSV under {path}")
    return cands[0]


def _col(cols: List[str], names: List[str]) -> str:
    for n in names:
        if n in cols:
            return n
    raise KeyError(f"None of {names} in {cols}")


def prepare_data(path: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """X = [N,3,224,224] ImageNet-normalised images, y = [N,2] lat/lon (degrees)."""
    csv_path = _locate_csv(Path(path))
    df = pd.read_csv(csv_path)
    cols = df.columns.tolist()
    ic = _col(cols, ["image_path", "filepath", "image", "path", "file_name"])
    la = _col(cols, ["Latitude", "latitude", "lat"])
    lo = _col(cols, ["Longitude", "longitude", "lon"])
    xs, ys = [], []
    for _, row in df.iterrows():  # one input per row, order preserved
        p = Path(str(row[ic]))
        if not p.is_absolute():
            p = (csv_path.parent / p).resolve()
        img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")  # respect EXIF orientation
        xs.append(_TF(img))
        ys.append(torch.tensor([float(row[la]), float(row[lo])], dtype=torch.float64))
    return torch.stack(xs), torch.stack(ys)
