"""Image backbones via timm, plus an optional RETFound loader."""
from __future__ import annotations

import timm
import torch
from torch import nn

RETFOUND_ARCH = "vit_large_patch16_224"  # RETFound-MAE architecture


def create_backbone(name: str, pretrained: bool = True, retfound_weights: str | None = None) -> tuple[nn.Module, int]:
    """Return (feature_extractor, feature_dim). The extractor outputs pooled features."""
    if name == "retfound":
        model = timm.create_model(RETFOUND_ARCH, pretrained=False, num_classes=0, global_pool="avg")
        if retfound_weights:
            load_retfound_weights(model, retfound_weights)
        else:
            print("[warn] backbone=retfound but model.retfound_weights is empty; using random init")
    else:
        model = timm.create_model(name, pretrained=pretrained, num_classes=0)
    return model, model.num_features


def load_retfound_weights(model: nn.Module, path: str) -> None:
    """Load a RETFound checkpoint (from https://github.com/rmaphoh/RETFound_MAE)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    state = {k: v for k, v in state.items() if not k.startswith(("head.", "decoder", "mask_token"))}
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[retfound] loaded. missing={len(missing)} unexpected={len(unexpected)}")
