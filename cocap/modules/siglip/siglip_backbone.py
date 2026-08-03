# -*- coding: utf-8 -*-
"""Online SigLIP2 vision backbone — drop-in replacement for CLIP ViT-B/16.

Same contract as CLIP in the CLS-only baseline: one frozen vision tower turns
each GOP's I-frame into a summary ("CLS") token plus 196 spatial tokens. The
SigLIP2 timm checkpoint (`vit_base_patch16_siglip_224.v2_webli`) is loaded from
a LOCAL directory (no HuggingFace / network) and kept fully FROZEN — nothing
new is trained here. The only trainable pieces downstream stay exactly as with
CLIP: the modality projector and the GPT-2 LoRA adapters.

SigLIP2's summary token is its MAP-pool head output (`forward_head`), which is
the CLS-equivalent. Returns, given a stack of frames:
  cls     : [N, 768]        frozen MAP-pooled summary token
  spatial : [N, 196, 768]   frozen patch tokens
"""

import glob
import logging
import os
from typing import Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# The frozen SigLIP2 tower expects [-1, 1] normalization (mean=std=0.5). The
# dataset hands us frames already normalized with ImageNet stats, so we invert
# that and re-normalize to SigLIP space inside the backbone — exact and fully
# contained, no dataset changes needed.
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
_SIGLIP_MEAN = (0.5, 0.5, 0.5)
_SIGLIP_STD = (0.5, 0.5, 0.5)

_TIMM_ARCH = "vit_base_patch16_siglip_224"


def _resolve_local_checkpoint(model_path: str) -> str:
    """Resolve a local SigLIP2 timm .safetensors file from a path or directory."""
    if os.path.isfile(model_path) and model_path.endswith(".safetensors"):
        return model_path
    if not os.path.isdir(model_path):
        raise FileNotFoundError(
            f"SigLIP2 model path not found: {model_path}. Point it at the local "
            "siglip2_model dir (containing the .safetensors timm checkpoint)."
        )
    for cand in ("vit_base_patch16_siglip_224.v2_webli.safetensors", "model.safetensors"):
        p = os.path.join(model_path, cand)
        if os.path.isfile(p):
            return p
    safes = sorted(glob.glob(os.path.join(model_path, "*.safetensors")))
    if safes:
        return safes[0]
    raise FileNotFoundError(f"No .safetensors checkpoint found under {model_path}.")


class SigLIP2Backbone(nn.Module):
    """Frozen SigLIP2 ViT-B/16 tower. Same output contract as the CLIP encoder."""

    def __init__(self, model_path: str, num_patches: int = 196):
        super().__init__()
        try:
            import timm
            from timm.models import load_checkpoint
        except Exception as e:  # pragma: no cover
            raise RuntimeError("timm is required for the SigLIP2 backbone.") from e

        ckpt = _resolve_local_checkpoint(model_path)
        self.tower = timm.create_model(_TIMM_ARCH, pretrained=False, num_classes=0)
        load_checkpoint(self.tower, ckpt)
        logger.info("Loaded frozen SigLIP2 tower from %s", ckpt)

        for p in self.tower.parameters():
            p.requires_grad = False
        self.tower.eval()

        self.num_patches = int(num_patches)

        self.register_buffer(
            "renorm_scale",
            torch.tensor([s_in / s_sg for s_in, s_sg in zip(_IMAGENET_STD, _SIGLIP_STD)]).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "renorm_shift",
            torch.tensor(
                [(m_in - m_sg) / s_sg for m_in, m_sg, s_sg in zip(_IMAGENET_MEAN, _SIGLIP_MEAN, _SIGLIP_STD)]
            ).view(1, 3, 1, 1),
            persistent=False,
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.tower.eval()  # frozen tower stays in eval regardless of parent mode
        return self

    def _to_siglip_norm(self, x: torch.Tensor) -> torch.Tensor:
        # x is ImageNet-normalized; map exactly into SigLIP [-1, 1] space:
        # x_siglip = x * (in_std / sg_std) + (in_mean - sg_mean) / sg_std.
        scale = self.renorm_scale.to(device=x.device, dtype=x.dtype)
        shift = self.renorm_shift.to(device=x.device, dtype=x.dtype)
        return x * scale + shift

    @torch.no_grad()
    def forward(self, frames: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """frames: [N, 3, 224, 224] (ImageNet-normalized) -> (cls[N,768], spatial[N,196,768])."""
        x = self._to_siglip_norm(frames)
        spatial = self.tower.forward_features(x)  # [N, 196, 768]
        if spatial.shape[1] != self.num_patches:
            spatial = torch.nn.functional.interpolate(
                spatial.transpose(1, 2), size=self.num_patches, mode="linear", align_corners=False
            ).transpose(1, 2)
        # SigLIP2 summary token = MAP-pool head output (the CLS-equivalent).
        cls = self.tower.forward_head(spatial, pre_logits=True)  # [N, 768]
        return cls.float(), spatial.float()
