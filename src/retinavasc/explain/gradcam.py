"""Grad-CAM heatmaps: where in the retina is the model looking?

Works for CNN backbones (EfficientNet, ResNet) out of the box. For ViTs
(DINOv2, RETFound) Grad-CAM needs a reshape transform; the
`pytorch-grad-cam` library (pip: grad-cam) documents this.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
from torch import nn


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.activations = self.gradients = None
        target_layer.register_forward_hook(lambda m, i, o: setattr(self, "activations", o))
        target_layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "gradients", go[0]))

    def __call__(self, x: torch.Tensor) -> np.ndarray:
        self.model.eval()
        self.model.zero_grad()
        logit = self.model(x)
        logit.sum().backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activations).sum(dim=1)).detach()
        cam = cam[0].cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cv2.resize(cam, (x.shape[-1], x.shape[-2]))


def last_conv_layer(model: nn.Module) -> nn.Module:
    convs = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    if not convs:
        raise ValueError("No Conv2d layer found (ViT backbone?). Use pytorch-grad-cam with a reshape_transform.")
    return convs[-1]


def overlay(rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    cam = cv2.resize(cam, (rgb.shape[1], rgb.shape[0]))
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return (alpha * heat + (1 - alpha) * rgb).astype(np.uint8)
