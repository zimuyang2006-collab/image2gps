"""How far does the MOST BASIC method get with our photos?  No training, no tricks:
off-the-shelf pretrained network (ImageNet ResNet-18 / ImageNet ConvNeXt-Tiny / DINOv2 ViT-S CLS, as downloaded)
-> one global descriptor of the 224 x 224 image (course input) -> nearest photos (cosine) -> their GPS.
Rules: 1-NN, and plain mean of the k = 3 / 5 / 10 nearest photos.
Query sets:
  holdout  : 96 photos of 14 whole stations never in the database (database 984)            [dataset_holdout]
  crossday : the 197 photos of 11-30 against the 1080 photos of 11-21..24 (another day)
  samples  : the 10 course samples (Sept 2024) against all 1277 own photos
Output: report_materials/results/basic_knn_out.txt.   Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe basic_knn.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import types
from PIL import Image, ImageOps
from torchvision import models, transforms

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
OUT = ROOT / "report_materials" / "results" / "basic_knn_out.txt"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TF = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
sys.path.insert(0, str(HERE))


def nets():
    r = models.resnet18(weights="DEFAULT"); r.fc = torch.nn.Identity()
    c = models.convnext_tiny(weights="DEFAULT"); c.classifier[2] = torch.nn.Identity()
    from dino_vendor_src import DINO_SRC
    m = types.ModuleType("dv"); exec(compile(DINO_SRC, "dv", "exec"), m.__dict__)
    d = m.vit_small(patch_size=14, img_size=518, init_values=1.0, ffn_layer="mlp", block_chunks=0,
                    num_register_tokens=0, interpolate_antialias=False, interpolate_offset=0.1)
    d.load_state_dict(torch.load(ROOT / "dinov2_env" / "torch_home" / "hub" / "checkpoints" / "dinov2_vits14_pretrain.pth",
                                 map_location="cpu"))
    return {"ResNet-18 (ImageNet)": r, "ConvNeXt-Tiny (ImageNet)": c, "DINOv2 ViT-S CLS": d}


@torch.no_grad()
def feats(net, paths):
    net.eval().to(DEV); out = []
    for i in range(0, len(paths), 64):
        x = torch.stack([TF(ImageOps.exif_transpose(Image.open(p)).convert("RGB")) for p in paths[i:i + 64]]).to(DEV)
        out.append(F.normalize(net(x).float(), dim=1).cpu())
    return torch.cat(out)


def hav(a, b):
    a, b = np.radians(a), np.radians(b)
    h = np.sin((b[..., 0] - a[..., 0]) / 2) ** 2 + np.cos(a[..., 0]) * np.cos(b[..., 0]) * np.sin((b[..., 1] - a[..., 1]) / 2) ** 2
    return 2 * 6371000.0 * np.arcsin(np.sqrt(h))


def main():
    all2 = pd.read_csv(ROOT / "dataset_all2" / "train.csv"); base2 = ROOT / "dataset_all2"
    P = [base2 / f for f in all2.file_name]; Y = all2[["Latitude", "Longitude"]].values
    name2i = {Path(f).name: i for i, f in enumerate(all2.file_name)}
    ho_db = [name2i[Path(f).name] for f in pd.read_csv(ROOT / "dataset_holdout" / "train.csv").file_name]
    ho_q = [name2i[Path(f).name] for f in pd.read_csv(ROOT / "dataset_holdout" / "val.csv").file_name]
    sets = {"holdout (96 q, db 984)": (ho_q, ho_db), "crossday (197 q of 11-30, db 1080)": (list(range(1080, len(all2))), list(range(1080))),
            "samples (10 q, db 1277)": (None, list(range(len(all2))))}
    sa_dir = ROOT / "5190 final template" / "train"; sa = pd.read_csv(sa_dir / "metadata.csv")
    lines = []
    for name, net in nets().items():
        Fd = feats(net, P); Fs = feats(net, [sa_dir / f for f in sa.file_name])
        lines.append(f"\n=== {name} ===")
        for sname, (q, db) in sets.items():
            Q, Yq = (Fs, sa[["Latitude", "Longitude"]].values) if q is None else (Fd[q], Y[q])
            S = Q @ Fd[db].T; idx = S.topk(10, dim=1).indices.numpy(); Ydb = Y[db]
            row = []
            for k in (1, 3, 5, 10):
                e = hav(Yq, Ydb[idx[:, :k]].mean(1)); row.append(f"{k}-NN {e.mean():6.2f}")
            e1 = hav(Yq, Ydb[idx[:, 0]])
            lines.append(f"  {sname:36s} " + " | ".join(row) + f"   (1-NN median {np.median(e1):.1f}, >25 m {np.mean(e1 > 25) * 100:.0f}%)")
        print("\n".join(lines[-4:]), flush=True)
    OUT.write_text("Basic baseline: pretrained descriptor + nearest neighbours, no training, mean error (m)\n"
                   + "\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
