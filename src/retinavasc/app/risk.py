"""How the demo turns a calibrated probability into words (pure functions, tested).

The probability is never presented as a diagnosis. It is compared with the base rate
in the training data and put in one of three bands whose cut-offs come from the
validation split.
"""
from __future__ import annotations

# Share of training images labelled H in ODIR-5K after the quality check:
# 142 of 4,503 images in the train split (val 3.3%, test 3.3%).
BASE_RATE = 142 / 4503

# Band cut-offs on the CALIBRATED probability (Platt, outputs/efficientnet_b0_image_H/calibrator.json),
# both taken from the validation split (896 images), never from test:
#   LOWER_BELOW = 0.0164: median calibrated probability on val (half of val images fall below),
#                         about 0.5 times the base rate.
#   HIGHER_FROM = 0.0554: the val Youden threshold of the raw score (0.495), after calibration,
#                         about 1.8 times the base rate.
# Observed share of positive images per band, val / test: lower 0.9% / 0.9%,
# typical 1.8% / 1.7%, higher 12.8% / 14.2%.
LOWER_BELOW = 0.0164
HIGHER_FROM = 0.0554

BANDS = ("lower than average", "typical", "higher than average")

SENTENCES = {
    "lower than average": "The model found fewer of the retinal changes it learned from hypertensive "
                          "retinopathy than in most photos it was trained on.",
    "typical": "The model's score is in the usual range for the photos it was trained on.",
    "higher than average": "The model found more of the visible retinal changes it learned from hypertensive "
                           "retinopathy than in most photos it was trained on. This is not a diagnosis: "
                           "other eye conditions, such as retinal vein occlusion, can produce similar changes.",
}

DISCLAIMER = ("Research demo. The model was trained on hypertensive retinopathy visible in fundus photos "
              "(ODIR-5K), not on blood pressure readings. It does not measure blood pressure, it is not a "
              "medical device, and it must not be used for diagnosis or treatment decisions.")


def relative_risk(p_calibrated: float, base_rate: float = BASE_RATE) -> float:
    """Calibrated probability divided by the training base rate."""
    if not 0 < base_rate < 1:
        raise ValueError("base_rate must be between 0 and 1")
    return float(p_calibrated) / base_rate


def risk_band(p_calibrated: float, lower_below: float = LOWER_BELOW, higher_from: float = HIGHER_FROM) -> str:
    """One of BANDS. A probability exactly at a cut-off goes to the higher band."""
    if p_calibrated >= higher_from:
        return BANDS[2]
    if p_calibrated >= lower_below:
        return BANDS[1]
    return BANDS[0]


def describe_relative_risk(rr: float) -> str:
    """'about N times the average image in the training data', with N rounded sensibly."""
    if rr < 0.1:
        return "less than 0.1 times the average image in the training data"
    n = f"{rr:.1f}" if rr < 10 else f"{rr:.0f}"
    return f"about {n} times the average image in the training data"
