"""Lightweight image-quality gate.

Ungradable images (blurry, too dark, over-exposed, mostly black) add label noise.
This heuristic gate is a starting point; AutoMorph also outputs a learned quality
grade (Good / Usable / Reject) which you can switch to later.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from retinavasc.preprocessing.fundus import fundus_mask, resize_keep_aspect


@dataclass
class QualityReport:
    sharpness: float
    brightness: float
    fundus_fraction: float
    passed: bool
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


def assess_quality(
    rgb: np.ndarray,
    min_sharpness: float = 30.0,
    min_brightness: float = 20.0,
    max_brightness: float = 235.0,
    min_fundus_fraction: float = 0.25,
) -> QualityReport:
    rgb = resize_keep_aspect(rgb, 512)
    mask = fundus_mask(rgb)
    frac = float(mask.mean())
    green = rgb[..., 1]
    brightness = float(green[mask].mean()) if mask.any() else 0.0
    lap = cv2.Laplacian(green, cv2.CV_64F)
    sharpness = float(lap[mask].var()) if mask.any() else 0.0

    reasons = []
    if frac < min_fundus_fraction:
        reasons.append("retina not found / mostly black")
    if brightness < min_brightness:
        reasons.append("too dark")
    if brightness > max_brightness:
        reasons.append("over-exposed")
    if sharpness < min_sharpness:
        reasons.append("blurry")
    return QualityReport(sharpness, brightness, frac, not reasons, "; ".join(reasons) or "ok")
