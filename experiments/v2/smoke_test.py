"""Quick self-check of v2 (no pretrained download, no training). Run before the real training.
Checks: shapes, no NaN, frozen layer gets no gradient, masking works, all ablation switches build,
the data pipeline returns the right shapes, and CPU time per image."""
import sys, time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import model as M
import train as T

torch.manual_seed(0)
K = 8
base = {"origin": [39.95159444, -75.19161944], "scale_m": 50.0,
        "centers_m": (np.random.RandomState(0).uniform(-100, 100, (K, 2))).round(3).tolist(),
        "dim": 256, "layers": 2, "heads": 4,
        "use_weightmap": True, "use_transformer": True, "use_offset": True}

# 1. full model: shapes, gradients, masking
net = M.FourLayerNet(base, pretrained=False)
net.train()
x = torch.randn(4, 3, 224, 224)
valid = torch.ones(4, 14, 14, dtype=torch.bool); valid[1, :, :5] = False; valid[2, :7] = False
pos, logits, off, aux = net(x, valid, aux=True)
assert pos.shape == (4, 2) and logits.shape == (4, K) and off.shape == (4, K, 2), (pos.shape, logits.shape, off.shape)
assert aux["w"].shape == (4, 14, 14) and aux["a"].shape == (4, 14, 14)
assert torch.isfinite(pos).all() and torch.isfinite(logits).all()
assert float(aux["a"][1][:, :5].sum()) == 0.0, "masked tokens must get zero attention"
assert abs(float(aux["a"][0].sum()) - 1.0) < 1e-4
(pos.sum() + logits.sum() + off.sum()).backward()
frozen = [n for n, p in net.named_parameters() if not p.requires_grad]
assert all(p.grad is None for n, p in net.named_parameters() if n.startswith(("stem.", "stage1."))), "frozen layer got grad"
trainable_no_grad = [n for n, p in net.named_parameters() if p.requires_grad and p.grad is None]
print("1. full model OK; frozen tensors:", len(frozen), "| trainable tensors without grad:", trainable_no_grad[:5])

# 2. every ablation switch builds and runs
for flag in ("use_weightmap", "use_transformer", "use_offset"):
    cfg = dict(base); cfg[flag] = False
    n2 = M.FourLayerNet(cfg, pretrained=False).eval()
    with torch.no_grad():
        o = n2(x[:2], valid[:2])
    assert o[0].shape == (2, 2) and torch.isfinite(o[0]).all()
print("2. ablation switches OK")

# 3. leaderboard wrapper API (random weights, default CONFIG of model.py)
m = M.Model("__none__.pt").eval()
r = m.predict([torch.randn(3, 224, 224), torch.randn(3, 224, 224)])
assert len(r) == 2 and len(r[0]) == 2
print("3. Model.predict OK ->", r[0])

# 4. CPU time + parameter count
net.eval(); x1 = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    net(x1); t0 = time.time()
    for _ in range(5): net(x1)
print(f"4. CPU time per image: {(time.time()-t0)/5*1000:.0f} ms | params: {sum(p.numel() for p in net.parameters())/1e6:.1f} M "
      f"(trainable {sum(p.numel() for p in net.parameters() if p.requires_grad)/1e6:.1f} M)")

# 5. data pipeline on the real val.csv
data = HERE.parent / "dataset"
ds = T.GeoDS(data / "val.csv", (39.9517055785, -75.1915291880), True, True)  # train=True -> augmentation path
inv = []
for i in range(40):
    xx, vv, yy = ds[i % len(ds)]
    assert xx.shape == (3, 224, 224) and vv.shape == (196,) and vv.dtype == torch.bool and yy.shape == (2,)
    inv.append(1 - vv.float().mean().item())
print(f"5. data pipeline OK; average share of padded tokens in augmented samples: {np.mean(inv):.3f} (max {np.max(inv):.2f})")
print("ALL CHECKS PASSED")
