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


def test_automorph_merge_on_stem_and_disc_normalisation(tmp_path):
    import pandas as pd
    from retinavasc.biomarkers.automorph import load_automorph_features, merge_with_metadata

    csv = tmp_path / "Macular_Features.csv"
    pd.DataFrame({
        "Name": ["0_left.png", "0_right.png", "5_left.png"],
        "Disc_height": [100, 120, ""], "Disc_width": [100, 80, ""],
        "CRAE_Knudtson_zone_b": [150.0, 140.0, ""],
        "CRVE_Knudtson_zone_b": [200.0, 210.0, ""],
        "AVR_Knudtson_zone_b": [0.75, 0.6667, ""],
        "Cup_height": [30, 30, ""],
    }).to_csv(csv, index=False)
    am = load_automorph_features(csv)
    meta = pd.DataFrame({"filename": ["0_left.jpg", "0_right.jpg", "5_left.jpg", "9_left.jpg"], "H": [1, 1, 0, 0]})
    out = merge_with_metadata(meta, am)
    assert out.loc[0, "am_AVR_Knudtson_zone_b"] == 0.75           # .png matched .jpg
    assert abs(out.loc[0, "am_CRAE_Knudtson_zone_b_per_disc"] - 1.5) < 1e-9
    assert abs(out.loc[1, "am_CRVE_Knudtson_zone_b_per_disc"] - 2.1) < 1e-9
    assert math.isnan(out.loc[2, "am_AVR_Knudtson_zone_b"])        # blank -> NaN
    assert math.isnan(out.loc[3, "am_AVR_Knudtson_zone_b"])        # not in AutoMorph
    assert "am_Cup_height" not in out.columns
    assert len(out) == 4


def test_automorph_merge_fails_loudly_when_nothing_matches(tmp_path):
    import pandas as pd
    import pytest
    from retinavasc.biomarkers.automorph import load_automorph_features, merge_with_metadata

    csv = tmp_path / "m.csv"
    pd.DataFrame({"Name": ["x.png"], "AVR_Knudtson_zone_b": [0.7]}).to_csv(csv, index=False)
    with pytest.raises(ValueError):
        merge_with_metadata(pd.DataFrame({"filename": ["0_left.jpg"]}), load_automorph_features(csv))


def test_automorph_invalid_avr_and_raw_zone_file(tmp_path):
    import pandas as pd
    from retinavasc.biomarkers.automorph import load_automorph_features, merge_with_metadata

    # Raw per-zone file: no _zone_b suffix, -1 means "could not measure".
    csv = tmp_path / "Macular_Zone_B_Measurement.csv"
    pd.DataFrame({
        "Name": ["1_left.png", "2_left.png", "3_left.png", "4_left.png"],
        "Disc_height": [100, 100, 100, -1], "Disc_width": [100, 100, 100, -1],
        "CRAE_Knudtson": [150.0, -1, 140.0, -1],
        "CRVE_Knudtson": [200.0, 190.0, 210.0, -1],
        "AVR_Knudtson": [0.75, -0.005, -99.02, -1],
    }).to_csv(csv, index=False)
    am = load_automorph_features(csv)
    assert "am_AVR_Knudtson_zone_b" in am.columns                     # suffix added from the file name
    avr = am.set_index("image_stem")["am_AVR_Knudtson_zone_b"]
    assert avr["1_left"] == 0.75
    assert math.isnan(avr["2_left"])                                  # CRAE missing -> AVR invalid
    assert math.isnan(avr["3_left"])                                  # -99.02 out of range
    assert math.isnan(am.set_index("image_stem").loc["4_left", "am_disc_diameter"])
    meta = pd.DataFrame({"filename": [f"{i}_left.jpg" for i in range(1, 6)]})
    out = merge_with_metadata(meta, am)
    assert out["am_AVR_Knudtson_zone_b"].notna().sum() == 1
    assert out["am_CRVE_Knudtson_zone_b_per_disc"].notna().sum() == 3
