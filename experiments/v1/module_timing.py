"""CPU time of each module of submission_dino_v3 (8 threads), per photo / per pair:
ConvNeXt forward + 3x3 / 7x7 never-seen checks (batch 32, 224), DINOv2 ViT-S at 448 and 322 (CLS + patch tokens),
VLAD aggregation, LoFTR full vs coarse-only (one query vs 7 candidates, features of the candidates included).
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe module_timing.py
"""
import importlib.util, time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent; SUB = ROOT / "submission_dino_v3"


def t(fn, n=3):
    fn(); s = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - s) / n


def main():
    spec = importlib.util.spec_from_file_location("v3", SUB / "model.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    m = mod.Model(SUB / "model.pt").eval(); net = m.model
    torch.set_num_threads(8); cv2.setNumThreads(8)
    with torch.no_grad():
        x = torch.randn(32, 3, 224, 224)
        print(f"ConvNeXt + never-seen checks: {t(lambda: net(x)) / 32 * 1000:.0f} ms per photo (batch 32)")
        for L in (448, 322):
            w = (L * 3 // 4) // 14 * 14
            xd = torch.randn(8, 3, L, w)
            print(f"DINOv2 ViT-S {L}x{w}: {t(lambda: net.dino.forward_features(xd)) / 8 * 1000:.0f} ms per photo (batch 8)")
        tok = torch.randn(32 * 24, 384)
        print(f"VLAD aggregation: {t(lambda: net.vlad_embed(tok), 10) * 1000:.1f} ms per photo")
        g = torch.rand(1, 1, 256, 192); gs = torch.rand(7, 1, 256, 192); lf = net.loftr

        def full():
            fq = lf.extract_features(g); fc = lf.extract_features(gs)
            lf({"features0": {k: v.expand(7, *v.shape[1:]) for k, v in fq.items()}, "features1": fc})

        def coarse():
            b = lf.backbone
            cf = lambda z: lf.pos_encoding(b.layer3_outconv(b.layer3(b.layer2(b.layer1(b.relu(b.bn1(b.conv1(z))))))))
            c0 = cf(g).expand(7, -1, -1, -1); c1 = cf(gs)
            data = {"bs": 7, "stride_c": 8, "hw0_c": c0.shape[2:], "hw1_c": c1.shape[2:]}
            f0, f1 = lf.loftr_coarse(c0.flatten(2).transpose(1, 2).contiguous(), c1.flatten(2).transpose(1, 2).contiguous(),
                                     None, None)
            lf.coarse_matching(f0, f1, data, mask_c0=None, mask_c1=None)

        print(f"LoFTR full, 1 query vs 7 candidates (incl. candidate features): {t(full) * 1000:.0f} ms")
        print(f"LoFTR coarse only, same: {t(coarse) * 1000:.0f} ms")


if __name__ == "__main__":
    main()
