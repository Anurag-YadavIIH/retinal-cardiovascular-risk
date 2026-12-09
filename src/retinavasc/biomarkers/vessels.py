"""Classical (no deep learning) vessel segmentation + simple vascular biomarkers.

This is a BASELINE so the pipeline runs end to end on day one. For the real
project, replace the mask with AutoMorph's deep-learning segmentation and
artery/vein labels (see biomarkers/automorph.py), which also gives CRAE/CRVE/AVR.

Segmentation: morphological black-hat on the CLAHE green channel, then an
Otsu threshold inside the field of view. On ODIR this finds the main vessel
tree in ~0.03 s per image. (The first version used a Frangi filter with an Otsu
threshold on its raw output; on real ODIR images that kept only ~1% of the
retina as vessel, far below the ~5-10% expected, and took ~2 s per image.)

Images with almost no vessel contrast (heavy haze, cataract, blur) give NaN
biomarkers instead of numbers measured on noise. `vessel_contrast` is returned
for every image so you can check that cut-off.

Biomarkers computed here:
  vessel_contrast    99th percentile of the black-hat response (QC, not a biomarker)
  vessel_density     fraction of the retina covered by vessels
  fractal_dim        box-counting fractal dimension of the vessel tree (~1.4-1.5 healthy)
  tortuosity         mean (path length / chord length) over skeleton segments
  mean_vessel_width  mean vessel diameter in pixels (from the distance transform)
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage import filters, measure, morphology

from retinavasc.preprocessing.fundus import fundus_mask, green_clahe, resize_keep_aspect


def vessel_response(rgb: np.ndarray, size: int = 512, kernel: int = 11) -> tuple[np.ndarray, np.ndarray]:
    """Return (black-hat response, fov_mask). Vessels are thin dark lines, so a
    black-hat (closing minus image) with a disk wider than the vessels lights them up."""
    rgb = resize_keep_aspect(rgb, size)
    fov = fundus_mask(rgb)
    fov = ndi.binary_erosion(fov, structure=morphology.disk(6))  # drop the bright rim
    g = cv2.medianBlur(green_clahe(rgb), 3)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    resp = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, se).astype(float)
    resp[~fov] = 0
    return resp, fov


def segment_vessels(rgb: np.ndarray, size: int = 512, min_threshold: float = 6.0,
                    min_size: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """Return (vessel_mask, fov_mask)."""
    resp, fov = vessel_response(rgb, size)
    vals = resp[fov]
    if vals.size < 100 or vals.max() <= 0:
        return np.zeros_like(fov), fov
    thr = max(filters.threshold_otsu(vals), min_threshold)
    mask = remove_small(resp > thr, min_size)
    return mask, fov


def remove_small(mask: np.ndarray, min_size: int) -> np.ndarray:
    """Drop connected components smaller than min_size pixels."""
    labels, _ = ndi.label(mask, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())
    keep = sizes >= min_size
    keep[0] = False
    return keep[labels]


def fractal_dimension(mask: np.ndarray) -> float:
    """Box-counting fractal dimension of a binary mask.

    The mask is zero-padded up to a power-of-two square, so the whole image is
    counted. (Cropping to the top-left square instead drops vessels and crashed
    when all of them lay outside it.)
    """
    mask = mask.astype(bool)
    if mask.sum() == 0:
        return float("nan")
    n = 2 ** int(np.ceil(np.log2(max(mask.shape))))
    padded = np.zeros((n, n), bool)
    padded[: mask.shape[0], : mask.shape[1]] = mask
    sizes = 2 ** np.arange(int(np.log2(n)) - 1, 1, -1)
    counts = np.array([padded.reshape(n // s, s, n // s, s).any(axis=(1, 3)).sum() for s in sizes], dtype=float)
    ok = counts > 0
    if ok.sum() < 2:
        return float("nan")
    coeffs = np.polyfit(np.log(1.0 / sizes[ok]), np.log(counts[ok]), 1)
    return float(coeffs[0])


def _arc_length(seg: np.ndarray) -> float:
    """Length of a 1-pixel-wide path: orthogonal links count 1, diagonal links sqrt(2)."""
    orth = (seg[1:, :] & seg[:-1, :]).sum() + (seg[:, 1:] & seg[:, :-1]).sum()
    diag = (seg[1:, 1:] & seg[:-1, :-1]).sum() + (seg[1:, :-1] & seg[:-1, 1:]).sum()
    return float(orth + np.sqrt(2) * diag)


def tortuosity(mask: np.ndarray, min_len: int = 20) -> float:
    """Mean arc/chord ratio over skeleton segments (1.0 = perfectly straight)."""
    skel = morphology.skeletonize(mask)
    kernel = np.ones((3, 3), int)
    nb = ndi.convolve(skel.astype(int), kernel, mode="constant") - 1
    segments = skel & (nb <= 2)  # remove branch points so each piece is a simple path
    ratios = []
    for region in measure.regionprops(measure.label(segments, connectivity=2)):
        if region.area < min_len:
            continue
        seg = region.image
        seg_nb = ndi.convolve(seg.astype(int), kernel, mode="constant") - 1
        ends = np.argwhere(seg & (seg_nb == 1))
        if len(ends) != 2:  # loops or noisy pieces
            continue
        chord = float(np.linalg.norm(ends[0] - ends[1]))
        if chord > 0:
            ratios.append(_arc_length(seg) / chord)
    return float(np.mean(ratios)) if ratios else float("nan")


def mean_vessel_width(mask: np.ndarray) -> float:
    if mask.sum() == 0:
        return float("nan")
    dist = ndi.distance_transform_edt(mask)
    skel = morphology.skeletonize(mask)
    return float(2 * dist[skel].mean())


BIOMARKERS = ["vessel_density", "fractal_dim", "tortuosity", "mean_vessel_width"]


def vessel_biomarkers(rgb: np.ndarray, min_contrast: float = 15.0) -> dict[str, float]:
    """Biomarkers for one fundus image. NaN when there is too little vessel contrast
    to segment reliably (vessel_contrast < min_contrast)."""
    resp, fov = vessel_response(rgb)
    contrast = float(np.percentile(resp[fov], 99)) if fov.any() else 0.0
    out = {"vessel_contrast": contrast}
    if contrast < min_contrast:
        return {**out, **{k: float("nan") for k in BIOMARKERS}}
    mask, fov = segment_vessels(rgb)
    return {
        **out,
        "vessel_density": float(mask.sum() / max(fov.sum(), 1)),
        "fractal_dim": fractal_dimension(mask),
        "tortuosity": tortuosity(mask),
        "mean_vessel_width": mean_vessel_width(mask),
    }
