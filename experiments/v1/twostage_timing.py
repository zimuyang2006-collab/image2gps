"""Careful CPU timing (8 threads, warm-up, median of 10) of LoFTR coarse-only matching for one query:
  (a) 7 candidates at 256, (b) 20 at 256, (c) 20 at 160 + 7 at 256, (d) 20 at 192 + 7 at 256.
Two settings: candidate features not cached (worst case) and cached (submission keeps an LRU cache).
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe twostage_timing.py
"""
import statistics, sys, time, types
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
CKPT = ROOT / "loftr_env" / "torch_home" / "hub" / "checkpoints" / "loftr_outdoor.ckpt"


def main():
    sys.path.insert(0, str(HERE))
    from loftr_vendor_src import LOFTR_SRC
    lm = types.ModuleType("lv"); exec(compile(LOFTR_SRC, "lv", "exec"), lm.__dict__)
    lf = lm.LoFTR(pretrained=None); lf.load_state_dict(torch.load(CKPT, map_location="cpu")["state_dict"]); lf.eval()
    torch.set_num_threads(8); cv2.setNumThreads(8)
    rng = np.random.RandomState(0)

    def img(S):
        return torch.rand(1, 1, S, S * 3 // 4 // 8 * 8)

    def cfeat(x):
        b = lf.backbone
        return lf.pos_encoding(b.layer3_outconv(b.layer3(b.layer2(b.layer1(b.relu(b.bn1(b.conv1(x))))))))

    def match(c0, c1s):
        n = len(c1s); data = {"bs": n, "stride_c": 8, "hw0_c": c0.shape[2:], "hw1_c": c1s.shape[2:]}
        f0, f1 = lf.loftr_coarse(c0.expand(n, -1, -1, -1).flatten(2).transpose(1, 2).contiguous(),
                                 c1s.flatten(2).transpose(1, 2).contiguous(), None, None)
        lf.coarse_matching(f0, f1, data, mask_c0=None, mask_c1=None)
        a = data["mkpts0_c"].numpy(); b = data["mkpts1_c"].numpy(); bi = data["b_ids"].numpy()
        for t in range(n):                                   # RANSAC per pair, as in the submission
            s = bi == t
            if s.sum() >= 8:
                cv2.findFundamentalMat(a[s].astype(np.float32), b[s].astype(np.float32), cv2.FM_RANSAC, 4.0, 0.999, 5000)

    with torch.no_grad():
        cache = {S: torch.cat([cfeat(img(S)) for _ in range(20)]) for S in (160, 192, 256)}

        def run(cfg, cached):
            q = {S: cfeat(img(S)) for S in (160, 192, 256)}
            if cfg[0] is None:
                c = cache[256][:cfg[1]] if cached else torch.cat([cfeat(img(256)) for _ in range(cfg[1])])
                match(q[256], c)
            else:
                S1 = cfg[0]
                c = cache[S1] if cached else torch.cat([cfeat(img(S1)) for _ in range(20)])
                match(q[S1], c)
                c2 = cache[256][:7] if cached else torch.cat([cfeat(img(256)) for _ in range(7)])
                match(q[256], c2)

        cfgs = {"7 @256": (None, 7), "20 @256": (None, 20), "20 @160 + 7 @256": (160,), "20 @192 + 7 @256": (192,)}
        for cached in (False, True):
            for name, cfg in cfgs.items():
                run(cfg, cached)                               # warm-up
                ts = []
                for _ in range(10):
                    t0 = time.perf_counter(); run(cfg, cached); ts.append(time.perf_counter() - t0)
                print(f"{'cached' if cached else 'uncached':8s}  {name:18s}: median {statistics.median(ts):.2f} s per query")


if __name__ == "__main__":
    main()
