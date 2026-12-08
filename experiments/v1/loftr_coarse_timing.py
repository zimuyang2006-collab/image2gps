"""Read-only: CPU time of LoFTR COARSE-ONLY matching (backbone only to 1/8, coarse transformer + dual-softmax, no fine
stage) vs full LoFTR, at several image sizes, 4 threads. Uses the torch-only vendored LoFTR (v1/loftr_vendor_src.py).
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe loftr_coarse_timing.py
"""
import sys, time, types
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from loftr_vendor_src import LOFTR_SRC

lm = types.ModuleType("lv"); exec(compile(LOFTR_SRC, "lv", "exec"), lm.__dict__)
net = lm.LoFTR(pretrained=None)
net.load_state_dict(torch.load(ROOT / "loftr_env" / "torch_home" / "hub" / "checkpoints" / "loftr_outdoor.ckpt",
                               map_location="cpu")["state_dict"])
net.eval(); torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 4)


def coarse_feat(x):
    b = net.backbone
    x3 = b.layer3(b.layer2(b.layer1(b.relu(b.bn1(b.conv1(x))))))
    return net.pos_encoding(b.layer3_outconv(x3))


def coarse_match(c0, c1):
    data = {"bs": c0.size(0), "stride_c": 8, "hw0_c": c0.shape[2:], "hw1_c": c1.shape[2:]}
    f0 = c0.flatten(2).transpose(1, 2).contiguous(); f1 = c1.flatten(2).transpose(1, 2).contiguous()
    f0, f1 = net.loftr_coarse(f0, f1, None, None)
    net.coarse_matching(f0, f1, data, mask_c0=None, mask_c1=None)
    return data["mkpts0_c"], data["mkpts1_c"], data["mconf"], data["b_ids"]


with torch.no_grad():
    for long in (160, 192, 224, 256):
        h, w = long, (long * 3 // 4) // 8 * 8
        q = torch.rand(1, 1, h, w); cands = torch.rand(30, 1, h, w)
        coarse_feat(cands[:2])                                                     # warm-up
        t = time.time(); fc = coarse_feat(cands); t_db = (time.time() - t) / 30
        t = time.time(); fq = coarse_feat(q); coarse_match(fq.expand(30, -1, -1, -1), fc); t_m = time.time() - t
        print(f"coarse-only long {long}: db feature {t_db:.3f} s/img | query + 30 pairs {t_m:.2f} s", flush=True)
