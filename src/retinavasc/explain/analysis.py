"""Quantitative explainability: turn Grad-CAM heatmaps and occlusion into numbers.

Grad-CAM pictures alone are anecdotes (Prasad et al. 2024 show one). This module
measures, over many images:
  * where attention goes: share of Grad-CAM mass on vessels, on the optic disc,
    and outside the retina, relative to how much area each covers ("enrichment";
    1.0 = no more attention than its area would give by chance)
  * whether the heatmaps depend on the learned weights at all (sanity check:
    randomise the top layers and see if the maps change; Adebayo et al. 2018)
  * whether the model needs a region (occlusion: inpaint vessels or the disc,
    re-score, compare with inpainting a matched control region)

All masks are mapped into the model's input frame (the eval transform resizes the
shorter side to image_size, then centre-crops), so they line up with the CAM.
The optic disc is located with a simple brightness heuristic, not a trained
detector; it can be pulled towards bright exudates. Treat disc numbers as approximate.
"""
from __future__ import annotations

import copy

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from retinavasc.biomarkers.vessels import segment_vessels
from retinavasc.preprocessing.fundus import fundus_mask

REGIONS = ("vessels", "disc")


# ---------------------------------------------------------------- geometry

def to_model_frame(arr: np.ndarray, size: int = 224, interpolation: int = cv2.INTER_NEAREST) -> np.ndarray:
    """Apply the eval geometry (shorter side -> size, centre crop) to an image or mask."""
    is_bool = arr.dtype == bool
    a = arr.astype(np.uint8) if is_bool else arr
    h, w = a.shape[:2]
    s = size / min(h, w)
    nh, nw = max(size, int(round(h * s))), max(size, int(round(w * s)))
    r = cv2.resize(a, (nw, nh), interpolation=interpolation)
    top, left = int(round((nh - size) / 2.0)), int(round((nw - size) / 2.0))
    out = r[top:top + size, left:left + size]
    return out.astype(bool) if is_bool else out


def vessel_mask_full(rgb: np.ndarray) -> np.ndarray:
    """Vessel mask at the image's own resolution."""
    m, _ = segment_vessels(rgb)
    return cv2.resize(m.astype(np.uint8), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)


def optic_disc(rgb: np.ndarray, radius_frac: float = 0.075) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Heuristic disc: brightest heavily-blurred spot inside the (eroded) field of view.
    Returns (mask, (cy, cx, r)). radius_frac ~0.075 of the image size fits ODIR's 45-degree photos."""
    h, w = rgb.shape[:2]
    d = max(h, w)
    fov = fundus_mask(rgb)
    if fov.sum() == 0:
        return np.zeros((h, w), bool), (h // 2, w // 2, 0)
    k = max(3, int(d * 0.1) | 1)
    fov_er = cv2.erode(fov.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)
    if fov_er.sum() == 0:
        fov_er = fov
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    blur = cv2.GaussianBlur(g, (0, 0), sigmaX=d / 40)
    blur[~fov_er] = -1
    cy, cx = np.unravel_index(int(np.argmax(blur)), blur.shape)
    r = max(1, int(radius_frac * d))
    yy, xx = np.ogrid[:h, :w]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r, (int(cy), int(cx), r)


def region_masks(rgb: np.ndarray, size: int = 224) -> dict[str, np.ndarray]:
    """fov / vessels / disc masks in the model frame for one cropped fundus image."""
    disc, _ = optic_disc(rgb)
    return {
        "fov": to_model_frame(fundus_mask(rgb), size),
        "vessels": to_model_frame(vessel_mask_full(rgb), size),
        "disc": to_model_frame(disc, size),
    }


def attention_shares(cam: np.ndarray, masks: dict[str, np.ndarray]) -> dict[str, float]:
    """Share of CAM mass per region, the region's share of the retina, and their ratio."""
    fov = masks["fov"]
    total = float(cam.sum()) + 1e-8
    out = {"outside_fov_share": float(cam[~fov].sum()) / total}
    fov_area = max(int(fov.sum()), 1)
    for name in REGIONS:
        m = masks[name] & fov
        share = float(cam[m].sum()) / total
        area = float(m.sum()) / fov_area
        out[f"{name}_share"] = share
        out[f"{name}_area"] = area
        out[f"{name}_enrichment"] = share / area if area > 0 else float("nan")
    return out


# ---------------------------------------------------------------- Grad-CAM

def last_conv(model: nn.Module) -> nn.Module:
    convs = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    if not convs:
        raise ValueError("No Conv2d layer (ViT backbone?). Use attention rollout or grad-cam with a reshape_transform.")
    return convs[-1]


class BatchGradCAM:
    """Grad-CAM for a whole batch at once. Valid because the model is in eval mode
    (BatchNorm uses running stats), so samples don't interact."""

    def __init__(self, model: nn.Module, layer: nn.Module | None = None):
        self.model = model
        self.acts = self.grads = None
        for p in model.parameters():
            p.requires_grad_(True)
        self._h = (layer or last_conv(model)).register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        self.acts = output
        output.register_hook(lambda g: setattr(self, "grads", g))

    def __call__(self, x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = self.model(x)
            logits.sum().backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * self.acts).sum(1, keepdim=True)).detach()
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        flat = cam.flatten(1)
        lo, hi = flat.min(1).values[:, None, None], flat.max(1).values[:, None, None]
        cam = (cam - lo) / (hi - lo + 1e-8)
        prob = torch.sigmoid(logits.detach()).cpu().numpy()
        self.acts = self.grads = None  # drop the graph: frees GPU memory and keeps the model copyable
        self.model.zero_grad(set_to_none=True)
        return cam.cpu().numpy(), prob

    def remove(self):
        self._h.remove()


def randomized_copy(model: nn.Module, frac: float = 0.3, seed: int = 0) -> nn.Module:
    """Copy of the model with the top `frac` of its resettable layers re-initialised
    (cascading randomisation from the output side)."""
    torch.manual_seed(seed)
    m = copy.deepcopy(model)
    layers = [mod for mod in m.modules() if hasattr(mod, "reset_parameters") and list(mod.parameters(recurse=False))]
    for mod in layers[int(len(layers) * (1 - frac)):]:
        mod.reset_parameters()
    return m


# ---------------------------------------------------------------- occlusion

OCCLUSIONS = ("vessels", "vessels_control", "disc", "disc_control")


def occlude(rgb: np.ndarray, variant: str, seed: int = 0) -> np.ndarray:
    """Inpaint a region so the model can no longer see it.
    vessels_control: the vessel mask flipped both ways (same amount and shape of
    pixels, mostly landing off the vessels). disc_control: a disc-sized circle at a
    random spot inside the retina, away from the disc."""
    if variant == "original":
        return rgb
    if variant.startswith("vessels_fade_"):
        # Dose-response: blend towards the vessel-inpainted image. Fade 0.5 = vessels at half contrast.
        a = float(variant.rsplit("_", 1)[1])
        full = occlude(rgb, "vessels", seed)
        return np.clip(rgb.astype(np.float32) * (1 - a) + full.astype(np.float32) * a, 0, 255).astype(np.uint8)
    h, w = rgb.shape[:2]
    fov = fundus_mask(rgb)
    if variant in ("vessels", "vessels_control"):
        m = vessel_mask_full(rgb)
        if variant == "vessels_control":
            m = m[::-1, ::-1] & fov
        m = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8))
        radius = 3
    elif variant in ("disc", "disc_control"):
        disc, (cy, cx, r) = optic_disc(rgb)
        r = int(r * 1.3)  # cover the rim
        if variant == "disc_control":
            rng = np.random.default_rng(seed)
            ys, xs = np.nonzero(cv2.erode(fov.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)))
            far = (ys - cy) ** 2 + (xs - cx) ** 2 > (3 * r) ** 2
            if far.any():
                i = rng.choice(np.flatnonzero(far))
                cy, cx = int(ys[i]), int(xs[i])
        yy, xx = np.ogrid[:h, :w]
        m = ((yy - cy) ** 2 + (xx - cx) ** 2 <= r * r).astype(np.uint8)
        radius = 7
    else:
        raise ValueError(f"unknown occlusion variant {variant!r}")
    return cv2.inpaint(np.ascontiguousarray(rgb), m, radius, cv2.INPAINT_TELEA)
