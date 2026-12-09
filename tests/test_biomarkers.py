import math

import cv2
import numpy as np

from retinavasc.biomarkers.caliber import avr, crae, crve
from retinavasc.biomarkers.vessels import fractal_dimension, vessel_biomarkers
from retinavasc.preprocessing.fundus import crop_to_fundus
from retinavasc.preprocessing.quality import assess_quality


def fake_fundus(size=400):
    img = np.zeros((size, size, 3), np.uint8)
    cv2.circle(img, (size // 2, size // 2), int(size * 0.45), (190, 80, 40), -1)
    for a in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        end = (int(size / 2 + 150 * np.cos(a)), int(size / 2 + 150 * np.sin(a)))
        cv2.line(img, (size // 2, size // 2), end, (110, 30, 20), 4)
    return img


def test_crae_single_pair():
    assert math.isclose(crae([10, 10]), 0.88 * math.sqrt(200))


def test_crve_six_vessels_positive():
    assert crve([20, 18, 16, 15, 14, 12]) > 0


def test_avr_ratio():
    assert 0 < avr([10, 9, 8, 7, 6, 5], [15, 14, 13, 12, 11, 10]) < 1


def test_fractal_dimension_line_vs_filled():
    line = np.zeros((256, 256), bool)
    line[128, :] = True
    filled = np.ones((256, 256), bool)
    assert abs(fractal_dimension(line) - 1.0) < 0.1
    assert abs(fractal_dimension(filled) - 2.0) < 0.1


def test_crop_removes_black_border():
    img = fake_fundus()
    assert crop_to_fundus(img).shape[0] < img.shape[0]


def test_quality_rejects_black_image():
    assert not assess_quality(np.zeros((300, 300, 3), np.uint8)).passed


def test_vessel_biomarkers_keys():
    bio = vessel_biomarkers(fake_fundus())
    assert set(bio) == {"vessel_contrast", "vessel_density", "fractal_dim", "tortuosity", "mean_vessel_width"}
    assert bio["vessel_density"] > 0


def test_fractal_dimension_vessels_off_corner():
    # Regression: vessels only in the bottom-right used to crash (top-left crop was empty).
    m = np.zeros((748, 768), bool)
    m[600:700, 650] = True
    m[650, 600:760] = True
    assert 0.5 < fractal_dimension(m) < 1.5


def test_featureless_image_gives_nan_biomarkers():
    img = np.zeros((400, 400, 3), np.uint8)
    cv2.circle(img, (200, 200), 180, (190, 80, 40), -1)  # retina disc, no vessels
    bio = vessel_biomarkers(img)
    assert math.isnan(bio["vessel_density"]) and math.isnan(bio["fractal_dim"])
