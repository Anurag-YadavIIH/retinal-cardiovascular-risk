"""Knudtson revised formulas for summarising retinal vessel calibre.

CRAE = central retinal artery equivalent, CRVE = central retinal vein equivalent,
AVR = CRAE / CRVE. Lower AVR (arteriolar narrowing) is associated with hypertension.

Input: widths of the six largest arterioles (or venules) measured in the zone
0.5-1.0 disc diameters from the optic disc margin (AutoMorph does this for you).
Reference: Knudtson et al., Curr Eye Res 2003;27(3):143-149.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

ARTERY_K = 0.88
VEIN_K = 0.95


def _knudtson(widths: Sequence[float], k: float) -> float:
    w = sorted((float(x) for x in widths if x and x > 0), reverse=True)[:6]
    if not w:
        return float("nan")
    while len(w) > 1:
        w.sort(reverse=True)
        paired = []
        while len(w) > 1:
            big, small = w.pop(0), w.pop(-1)  # pair largest with smallest
            paired.append(k * math.sqrt(big**2 + small**2))
        paired.extend(w)  # odd one out carries to the next round
        w = paired
    return w[0]


def crae(arteriole_widths: Sequence[float]) -> float:
    return _knudtson(arteriole_widths, ARTERY_K)


def crve(venule_widths: Sequence[float]) -> float:
    return _knudtson(venule_widths, VEIN_K)


def avr(arteriole_widths: Sequence[float], venule_widths: Sequence[float]) -> float:
    a, v = crae(arteriole_widths), crve(venule_widths)
    return a / v if v and not math.isnan(v) else float("nan")
