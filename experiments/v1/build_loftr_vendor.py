"""Turn kornia's LoFTR (Apache-2.0, ../loftr_env/lib/kornia/feature/loftr) into ONE torch-only source string, so a
submission can run LoFTR without kornia. Writes v1/loftr_vendor_src.py (a Python file holding the source as text) and
checks that the vendored model gives exactly the same matches as kornia on a real pair.
Usage (from v1, PowerShell):
  $env:PYTHONPATH="..\\loftr_env\\lib"; $env:TORCH_HOME="..\\loftr_env\\torch_home"; ..\\.venv5190\\Scripts\\python.exe build_loftr_vendor.py
"""
import re, types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
KL = ROOT / "loftr_env" / "lib" / "kornia" / "feature" / "loftr"
ORDER = ["utils/position_encoding.py", "loftr_module/linear_attention.py", "loftr_module/transformer.py",
         "loftr_module/fine_preprocess.py", "backbone/resnet_fpn.py", "backbone/__init__.py",
         "utils/coarse_matching.py", "utils/fine_matching.py", "loftr.py"]
HEADER = '''# LoFTR, vendored from kornia 0.9.2 (kornia/feature/loftr), Copyright 2018 Kornia Team,
# licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
# Based on "LoFTR: Detector-Free Local Feature Matching with Transformers" (Sun et al., CVPR 2021).
# Changes: merged into one module; kornia helpers replaced by the torch-only equivalents below; no weight download.
import copy, math
from contextlib import nullcontext
from typing import Any, Dict, List, Literal, Optional, Tuple, Type, Union
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import Dropout


def _at_least_float32(x):
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


def _autocast_disabled(device_type):
    return nullcontext()


def create_meshgrid(height, width, normalized_coordinates=True, device=None, dtype=None, align_corners=True):
    dt = dtype if dtype is not None else torch.empty(0, device=device).dtype
    xs = torch.arange(width, device=device, dtype=dt); ys = torch.arange(height, device=device, dtype=dt)
    if normalized_coordinates:
        xs = (xs / (width - 1) - 0.5) * 2 if width > 1 else xs * 0.0
        ys = (ys / (height - 1) - 0.5) * 2 if height > 1 else ys * 0.0
    return torch.stack(torch.meshgrid([xs, ys], indexing="ij"), dim=-1).permute(1, 0, 2).unsqueeze(0)


def spatial_expectation2d(input, normalized_coordinates=True):
    b, c, h, w = input.shape
    gd = torch.float32 if input.dtype in (torch.float16, torch.bfloat16) else input.dtype
    grid = create_meshgrid(h, w, normalized_coordinates, input.device, gd).to(input.dtype)
    px, py = grid[..., 0].reshape(-1), grid[..., 1].reshape(-1)
    fl = input.reshape(b, c, h * w)
    return torch.cat([torch.sum(px * fl, -1, keepdim=True), torch.sum(py * fl, -1, keepdim=True)], -1).view(b, c, 2)


def hf_url(*a):
    return ""


def load_state_dict_from_url(*a, **k):
    raise RuntimeError("weights are loaded from model.pt in the submission")
'''


def strip(src: str) -> str:
    out, skip = [], False
    for line in src.splitlines():
        s = line.strip()
        if skip:                                                    # inside a multi-line import ( ... )
            skip = not s.endswith(")"); continue
        if s.startswith("#") and not out:                           # license header of each file (kept once in HEADER)
            continue
        if re.match(r"^(from \.|from kornia|import kornia|from __future__|from typing |import copy|import math|"
                    r"import torch|from torch|import torch\.nn)", s) and not line.startswith(" "):
            skip = s.endswith("(") ; continue
        out.append(line)
    t = "\n".join(out)
    return t.replace("dsnt.spatial_expectation2d", "spatial_expectation2d")


def build() -> str:
    parts = [HEADER]
    for f in ORDER:
        parts.append(f"\n# ======== {f} ========\n" + strip((KL / f).read_text(encoding="utf-8")))
    return "\n".join(parts)


def main():
    src = build()
    (HERE / "loftr_vendor_src.py").write_text("LOFTR_SRC = " + repr(src) + "\n", encoding="utf-8")
    # check: identical output to kornia
    import numpy as np, torch
    from PIL import Image
    from kornia.feature import LoFTR as KLoFTR
    mod = types.ModuleType("loftr_vendor"); exec(compile(src, "loftr_vendor", "exec"), mod.__dict__)
    ref = KLoFTR(pretrained="outdoor").eval()
    ven = mod.LoFTR(pretrained=None); ven.load_state_dict(ref.state_dict()); ven.eval()
    ims = sorted((ROOT / "dataset_all").glob("../dataset/images/*.jpg"))[:2]
    t = [torch.from_numpy(np.asarray(Image.open(p).convert("L").resize((192, 256)), dtype=np.float32) / 255)[None, None]
         for p in ims]
    with torch.no_grad():
        a = ref({"image0": t[0], "image1": t[1]}); b = ven({"image0": t[0], "image1": t[1]})
    same = all(torch.equal(a[k], b[k]) for k in ("keypoints0", "keypoints1", "confidence"))
    print(f"vendored source {len(src.splitlines())} lines; matches {len(a['confidence'])}; identical to kornia: {same}")


if __name__ == "__main__":
    main()
