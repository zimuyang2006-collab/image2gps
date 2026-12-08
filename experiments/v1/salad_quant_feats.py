"""SALAD 322x322 descriptors of the 1080 own photos with compressed ViT-B weights, to test compression on the holdout:
  q8      : int8, one scale per output channel (= v5c / v6)
  q4g64   : 4-bit asymmetric, groups of 64 input weights (scale + zero per group, float16)
  q4g128  : same, groups of 128
  q4g32 / q4g64mlp : groups of 32 / 4-bit only for the MLP matrices (rest int8)   (tags can be given as args)
Only 2-D weight matrices of the ViT-B backbone (>= 4096 entries) get 4-bit; the patch-embedding conv stays int8.
Prints cosine similarity to the float descriptors; saves v1/salad_sq322_<tag>.npz (key 'db').
Usage (from v1, TORCH_HOME=../dinov2_env/torch_home):  ..\\.venv5190\\Scripts\\python.exe salad_quant_feats.py
"""
import copy, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
ALL = ROOT / "dataset_all" / "train.csv"
sys.path.insert(0, str(HERE))
import salad_model                      # noqa: E402
from dino_vlad import MEAN, STD          # noqa: E402
from build_v5c import q8                 # noqa: E402


def q4(w, g):
    """4-bit asymmetric group quantisation of a 2-D matrix along the input dim -> dequantised float tensor."""
    o, i = w.shape; assert i % g == 0, (w.shape, g)
    x = w.float().reshape(o, i // g, g); lo, hi = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
    s = ((hi - lo) / 15).clamp(min=1e-8).half().float(); lo = lo.half().float()
    q = torch.round((x - lo) / s).clamp(0, 15)
    return (q * s + lo).reshape(o, i)


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    al = pd.read_csv(ALL)
    imgs = [ImageOps.exif_transpose(Image.open(ALL.parent / f)).convert("RGB") for f in al.file_name]
    X = [((torch.from_numpy(np.asarray(im.resize((322, 322), Image.BICUBIC), dtype=np.float32) / 255).permute(2, 0, 1)
           - MEAN) / STD) for im in imgs]
    base = salad_model.load_salad(ROOT / "vpr_env" / "checkpoints").eval()
    names = [k for k, p in base.named_parameters() if k.startswith("backbone.") and k.endswith(".weight")
             and p.dim() >= 2 and p.numel() >= 4096]
    print(len(names), "matrices", sum(dict(base.named_parameters())[k].numel() for k in names) / 1e6, "M params")

    def desc(m):
        m = m.to(dev); out = []
        with torch.no_grad():
            for i in range(0, len(X), 16):
                out.append(F.normalize(m(torch.stack(X[i:i + 16]).to(dev)).float(), dim=1).cpu())
        m.cpu(); return torch.cat(out).numpy()

    ref = desc(base)
    for tag in (sys.argv[1:] or ["q8", "q4g64", "q4g128"]):
        m = copy.deepcopy(base); P = dict(m.named_parameters())
        with torch.no_grad():
            for k in names:
                w = P[k].data
                if tag == "q8" or w.dim() != 2 or (tag.endswith("mlp") and ".mlp." not in k):
                    a, s = q8(w, tuple(range(1, w.dim()))); P[k].data.copy_(a.float() * s.float())
                else:
                    P[k].data.copy_(q4(w, int(tag[3:].replace("mlp", ""))))
        D = desc(m); c = (D * ref).sum(1)
        print(f"{tag:7s} cos to float: mean {c.mean():.4f}  min {c.min():.4f}", flush=True)
        np.savez(HERE / f"salad_sq322_{tag}.npz", db=D)


if __name__ == "__main__":
    main()
