"""DINOv2 ViT-S/14 descriptors of the 1080 own photos and the 10 course samples, several variants, saved as
v1/dino_<variant>.npz (keys db [1080,d], q [10,d]) for retrieval_tune.py / dino_tune.py.
Images keep their aspect ratio: long edge L (224 or 322), both sides rounded to multiples of 14.
Variants:  cls<L>        CLS token
           mean<L>       mean of patch tokens
           gem<L>        GeM (p=3) of ReLU'd patch tokens
           meanmask<L>   like mean<L>, but for the samples only patches on SEEN 7x7 ConvNeXt locations are averaged
                         (fine never-seen rule of submission_loftr_v3: best similarity < 0.296)
           clsmean<L>    concat(cls, meanmask)  (each part L2-normalised)
Also prints CPU time per image (8 threads) for each L.
Needs TORCH_HOME=../dinov2_env/torch_home (weights + hub code).
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe dino_features.py
"""
import importlib.util, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
SUB = ROOT / "submission_knn_mask"; DB_CSV = ROOT / "dataset_all" / "train.csv"
SAMP = ROOT / "5190 final template" / "train"
MEAN, STD = torch.tensor([0.485, 0.456, 0.406])[:, None, None], torch.tensor([0.229, 0.224, 0.225])[:, None, None]
FINE_FLOOR = 0.296


def main():
    spec = importlib.util.spec_from_file_location("knn_mask_sub", SUB / "model.py")
    mod = importlib.util.module_from_spec(spec); sys.modules["knn_mask_sub"] = mod; spec.loader.exec_module(mod)
    sub = mod.Model(SUB / "model.pt").eval(); net = sub.model
    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True).eval()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    load = lambda p: ImageOps.exif_transpose(Image.open(p)).convert("RGB")
    db = pd.read_csv(DB_CSV); sa = pd.read_csv(SAMP / "metadata.csv")
    db_imgs = [load(DB_CSV.parent / f) for f in db.file_name]; sa_imgs = [load(SAMP / f) for f in sa.file_name]

    r3 = torch.arange(7) * 3 // 7; cell_of = (r3[:, None] * 3 + r3[None, :]).flatten()

    @torch.no_grad()
    def seen7(im):
        f4 = net.backbone.features(sub._prepare(im)[None].float())
        loc = F.normalize(f4.flatten(2).transpose(1, 2).float(), dim=-1)
        s = torch.einsum("bld,nqd->blnq", loc, net.db_cells.float()).masked_fill(
            ~net.nb[cell_of][None, :, None, :], float("-inf"))
        return (s.amax(dim=(2, 3))[0] >= FINE_FLOOR).view(7, 7).numpy()

    def tensor(im, L):
        s = L / max(im.size); w = max(14, round(im.width * s / 14) * 14); h = max(14, round(im.height * s / 14) * 14)
        x = torch.from_numpy(np.asarray(im.resize((w, h), Image.BICUBIC), dtype=np.float32) / 255).permute(2, 0, 1)
        return ((x - MEAN) / STD)[None]

    @torch.no_grad()
    def feats(im, L, model, device, seen=None):
        x = tensor(im, L).to(device); o = model.forward_features(x)
        cls = o["x_norm_clstoken"][0]; pt = o["x_norm_patchtokens"][0]                 # [P,384]
        gh, gw = x.shape[2] // 14, x.shape[3] // 14
        mean = pt.mean(0); gem = pt.clamp(min=1e-6).pow(3).mean(0).pow(1 / 3)
        if seen is not None:
            iy = (torch.arange(gh) + 0.5) / gh * 7; ix = (torch.arange(gw) + 0.5) / gw * 7
            m = torch.tensor(seen)[iy.long().clamp(max=6)][:, ix.long().clamp(max=6)].flatten().to(device)
            mm = pt[m].mean(0) if m.sum() >= 4 else mean
        else:
            mm = mean
        n = lambda v: F.normalize(v.float(), dim=0).cpu().numpy()
        return {"cls": n(cls), "mean": n(mean), "gem": n(gem), "meanmask": n(mm),
                "clsmean": np.concatenate([n(cls), n(mm)]) / np.sqrt(2)}

    dino_d = dino.to(dev)
    seen_q = [seen7(im) for im in sa_imgs]
    for L in (224, 322):
        t0 = time.time()
        D = [feats(im, L, dino_d, dev) for im in db_imgs]
        Q = [feats(im, L, dino_d, dev, seen_q[i]) for i, im in enumerate(sa_imgs)]
        for k in ("cls", "mean", "gem", "meanmask", "clsmean"):
            np.savez(HERE / f"dino_{k}{L}.npz", db=np.stack([d[k] for d in D]), q=np.stack([q[k] for q in Q]))
        print(f"L={L}: features saved ({time.time() - t0:.0f} s on {dev})", flush=True)
    # CPU timing
    dino_c = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True).eval()
    torch.set_num_threads(8)
    for L in (224, 322):
        t0 = time.time()
        for im in sa_imgs:
            feats(im, L, dino_c, torch.device("cpu"))
        print(f"L={L}: CPU {(time.time() - t0) / len(sa_imgs):.3f} s per photo (8 threads)", flush=True)


if __name__ == "__main__":
    main()
