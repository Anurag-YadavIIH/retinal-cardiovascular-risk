"""The in-browser demo (docs/web/retinavasc.js) must use the same numbers and words as the
Python demo (src/retinavasc/app/risk.py) and the saved Platt calibrator."""
import re
from pathlib import Path

import pytest

from retinavasc.app import risk

JS = Path(__file__).resolve().parents[1] / "docs" / "web" / "retinavasc.js"


@pytest.fixture(scope="module")
def js():
    return JS.read_text(encoding="utf-8")


def _num(js, name):
    return float(re.search(rf"const {name} = ([0-9.e-]+);", js).group(1))


def test_band_cut_offs_and_base_rate_match(js):
    assert _num(js, "LOWER_BELOW") == risk.LOWER_BELOW
    assert _num(js, "HIGHER_FROM") == risk.HIGHER_FROM
    assert "const BASE_RATE = 142 / 4503;" in js and risk.BASE_RATE == 142 / 4503


def test_sentences_and_disclaimer_match(js):
    flat = re.sub(r'"\s*\+\s*"', "", js)  # join the JS string concatenations
    for text in [*risk.SENTENCES.values(), risk.DISCLAIMER]:
        assert text in flat, text[:40]


def test_platt_parameters_match_the_calibrator(js):
    a = float(re.search(r"a: ([0-9.e-]+)", js).group(1))
    b = float(re.search(r"b: ([0-9.e-]+)", js).group(1))
    cal = Path(__file__).resolve().parents[1] / "outputs" / "efficientnet_b0_image_H" / "calibrator.json"
    if not cal.exists():
        pytest.skip("calibrator.json is a local output (run scripts/calibrate.py)")
    import json
    d = json.loads(cal.read_text())
    assert (a, b) == (d["a"], d["b"])
