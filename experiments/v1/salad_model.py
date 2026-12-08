"""DINOv2-SALAD (Izquierdo & Civera, CVPR 2024; github.com/serizba/salad, GPL-3.0) assembled with plain torch,
without pytorch_lightning: backbone = DINOv2 ViT-B/14 structure (weights come from the SALAD checkpoint, last 4 blocks
fine-tuned on GSV-Cities), aggregator = the repo's SALAD module. Output: 8448-d L2-normalised global descriptor.
Needs the SALAD repo in ../vpr_env/torch_home/hub/serizba_salad_main (torch.hub download) and the DINOv2 hub repo.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
SALAD_REPO = ROOT / "vpr_env" / "torch_home" / "hub" / "serizba_salad_main"
DINO_REPO = ROOT / "dinov2_env" / "torch_home" / "hub" / "facebookresearch_dinov2_main"
CKPT_URL = "https://github.com/serizba/salad/releases/download/v1.0.0/dino_salad.ckpt"


class Backbone(nn.Module):
    """Same attribute names / forward as SALAD's models/backbones/dinov2.py (norm_layer=True, return_token=True)."""

    def __init__(self):
        super().__init__()
        self.model = torch.hub.load(str(DINO_REPO), "dinov2_vitb14", source="local", pretrained=False)

    def forward(self, x):
        B, _, H, W = x.shape
        x = self.model.prepare_tokens_with_masks(x)
        for blk in self.model.blocks:
            x = blk(x)
        x = self.model.norm(x)
        t, f = x[:, 0], x[:, 1:]
        return f.reshape(B, H // 14, W // 14, 768).permute(0, 3, 1, 2), t


class SaladModel(nn.Module):
    def __init__(self):
        super().__init__()
        sys.path.insert(0, str(SALAD_REPO))
        from models.aggregators.salad import SALAD
        self.backbone = Backbone()
        self.aggregator = SALAD(num_channels=768, num_clusters=64, cluster_dim=128, token_dim=256)

    def forward(self, x):
        return self.aggregator(self.backbone(x))


def load_salad(dst_dir: Path) -> SaladModel:
    m = SaladModel()
    sd = torch.hub.load_state_dict_from_url(CKPT_URL, model_dir=str(dst_dir), map_location="cpu")
    sd = sd.get("state_dict", sd)
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not [k for k in missing if not k.startswith("backbone.model.mask_token")], missing
    return m.eval()
