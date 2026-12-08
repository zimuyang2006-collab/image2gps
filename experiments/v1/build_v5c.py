"""Build submission_v5c/model.pt (compressed v5): weight matrices (>= 2-D, >= 4096 values) of ConvNeXt ('backbone.'),
SALAD's ViT-B ('salad.vit.') and LoFTR ('loftr.') -> int8 with one float16 scale per output channel (symmetric,
max-abs / 127); db_cells and db_salad -> int8 with one scale per row. Everything else as in submission_v5.
model.py / preprocess.py must already be in submission_v5c.
Usage (from v1):  ..\\.venv5190\\Scripts\\python.exe build_v5c.py
"""
import importlib.util
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; DST = ROOT / "submission_v5c"


def q8(w: torch.Tensor, dims):
    w = w.float(); s = w.abs().amax(dim=dims, keepdim=True).clamp(min=1e-8) / 127.0
    return torch.round(w / s).clamp(-127, 127).to(torch.int8), s.half()


def main():
    sd = torch.load(ROOT / "submission_v5" / "model.pt", map_location="cpu")
    spec = importlib.util.spec_from_file_location("v5c", DST / "model.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    m = mod.Model(Path("__no_weights__")); net = m.model
    out = {}
    for k, v in sd.items():
        if k in net.q8_names or k in ("db_cells", "db_salad"):
            continue
        out[k] = v
    for i, k in enumerate(net.q8_names):
        w = sd[k]; out[f"q8w_{i}"], out[f"q8s_{i}"] = q8(w, tuple(range(1, w.dim())))
    out["db_cells_q8"], out["db_cells_s8"] = q8(sd["db_cells"], (2,))
    out["db_salad_q8"], out["db_salad_s8"] = q8(sd["db_salad"], (1,))
    expected = set(net.state_dict().keys()) - set(net.q8_names)
    assert set(out) == expected, (set(out) ^ expected)
    torch.save(out, DST / "model.pt")
    # reconstruction error check
    m2 = mod.Model(DST / "model.pt"); p2 = dict(m2.model.named_parameters()); worst = 0.0
    for k in net.q8_names:
        ref = sd[k].float(); worst = max(worst, float((p2[k] - ref).norm() / ref.norm()))
    cs = torch.nn.functional.cosine_similarity(m2.model.db_salad.float(), sd["db_salad"].float(), dim=1)
    print(f"submission_v5c/model.pt {(DST / 'model.pt').stat().st_size / 2**20:.1f} MB; {len(net.q8_names)} int8 matrices, "
          f"worst relative weight error {worst:.4f}; db_salad cosine to fp16: min {cs.min():.5f}")


if __name__ == "__main__":
    main()
