"""Basic fundus image preprocessing: field-of-view mask, crop, contrast enhancement."""
from __future__ import annotations

import cv2
import numpy as np


def fundus_mask(rgb: np.ndarray, thresh: int = 15) -> np.ndarray:
    """Boolean mask of the circular retina region (everything not near-black)."""
    red = rgb[..., 0]
    mask = (red > thresh).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return mask.astype(bool)


def crop_to_fundus(rgb: np.ndarray, pad: int = 4) -> np.ndarray:
    """Crop away black borders so the retina fills the frame."""
    mask = fundus_mask(rgb)
    if mask.sum() < 0.05 * mask.size:  # nothing sensible found, return unchanged
        return rgb
    ys, xs = np.where(mask)
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, rgb.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, rgb.shape[1])
    return rgb[y0:y1, x0:x1]


def green_clahe(rgb: np.ndarray, clip: float = 2.0, tile: int = 8) -> np.ndarray:
    """Green channel with CLAHE: vessels have the best contrast here."""
    green = rgb[..., 1]
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
    return clahe.apply(green)


def resize_keep_aspect(rgb: np.ndarray, size: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    scale = size / max(h, w)
    return cv2.resize(rgb, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
