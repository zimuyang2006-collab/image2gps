"""Turn the DINOv2 ViT code (facebookresearch/dinov2, Apache-2.0, downloaded by torch.hub into
../dinov2_env/torch_home/hub) into ONE torch-only source string, so a submission can run DINOv2 ViT-S/14 without the
repo. Writes v1/dino_vendor_src.py (DINO_SRC) and checks the vendored model gives the same output as torch.hub's.
Usage (from v1, TORCH_HOME=../dinov2_env/torch_home):  ..\\.venv5190\\Scripts\\python.exe build_dino_vendor.py
"""
import re, types
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
REPO = ROOT / "dinov2_env" / "torch_home" / "hub" / "facebookresearch_dinov2_main" / "dinov2"
ORDER = ["layers/drop_path.py", "layers/layer_scale.py", "layers/mlp.py", "layers/patch_embed.py",
         "layers/swiglu_ffn.py", "layers/attention.py", "layers/block.py", "models/vision_transformer.py"]
HEADER = '''# DINOv2 vision transformer, vendored from facebookresearch/dinov2 (main), Copyright (c) Meta Platforms, Inc. and
# affiliates, licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
# "DINOv2: Learning Robust Visual Features without Supervision" (Oquab et al., 2023).
# Changes: merged into one module (layers + models/vision_transformer.py); xformers stays optional (not used).
import logging, math, os, warnings
from functools import partial
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import Tensor
from torch.nn.init import trunc_normal_
os.environ.setdefault("XFORMERS_DISABLED", "1")
'''


def strip(src: str) -> str:
    out, skip = [], False
    for line in src.splitlines():
        s = line.strip()
        if skip:
            skip = not s.endswith(")"); continue
        if not line.startswith((" ", "\t")) and re.match(r"^(from \.|from dinov2|import dinov2)", s):
            if "NestedTensorBlock as Block" in s:
                out.append("Block = NestedTensorBlock")
            skip = s.endswith("("); continue
        out.append(line)
    return "\n".join(out)


def build() -> str:
    return HEADER + "\n".join(f"\n# ======== {f} ========\n" + strip((REPO / f).read_text(encoding="utf-8"))
                              for f in ORDER) + "\n"


def make(mod):
    return mod.vit_small(patch_size=14, img_size=518, init_values=1.0, ffn_layer="mlp", block_chunks=0,
                         num_register_tokens=0, interpolate_antialias=False, interpolate_offset=0.1)


def main():
    import torch
    src = build()
    (HERE / "dino_vendor_src.py").write_text("DINO_SRC = " + repr(src) + "\n", encoding="utf-8")
    ref = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True).eval()
    mod = types.ModuleType("dino_vendor"); exec(compile(src, "dino_vendor", "exec"), mod.__dict__)
    ven = make(mod); ven.load_state_dict(ref.state_dict()); ven.eval()
    x = torch.randn(2, 3, 448, 336)
    with torch.no_grad():
        a = ref.forward_features(x)["x_norm_clstoken"]; b = ven.forward_features(x)["x_norm_clstoken"]
    print(f"vendored DINOv2 source {len(src.splitlines())} lines; max |diff| of CLS = {(a - b).abs().max():.2e}")


if __name__ == "__main__":
    main()
