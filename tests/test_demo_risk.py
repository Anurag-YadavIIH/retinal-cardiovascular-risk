import pytest

from retinavasc.app.risk import (BANDS, BASE_RATE, HIGHER_FROM, LOWER_BELOW, describe_relative_risk,
                                 relative_risk, risk_band)


def test_relative_risk_is_probability_over_base_rate():
    assert relative_risk(BASE_RATE) == pytest.approx(1.0)
    assert relative_risk(0.10, base_rate=0.025) == pytest.approx(4.0)
    assert relative_risk(0.0) == 0.0
    with pytest.raises(ValueError):
        relative_risk(0.1, base_rate=0.0)


def test_risk_band_cut_offs_and_order():
    assert LOWER_BELOW < BASE_RATE < HIGHER_FROM
    assert risk_band(0.0) == BANDS[0] == "lower than average"
    assert risk_band(LOWER_BELOW - 1e-9) == "lower than average"
    assert risk_band(LOWER_BELOW) == "typical"  # a value at a cut-off goes up
    assert risk_band(BASE_RATE) == "typical"
    assert risk_band(HIGHER_FROM) == "higher than average"
    assert risk_band(0.9) == "higher than average"
    # Bands never go down as the probability rises.
    ps = [i / 1000 for i in range(1001)]
    ranks = [BANDS.index(risk_band(p)) for p in ps]
    assert ranks == sorted(ranks)


def test_relative_risk_wording():
    assert describe_relative_risk(0.05) == "less than 0.1 times the average image in the training data"
    assert describe_relative_risk(0.52) == "about 0.5 times the average image in the training data"
    assert describe_relative_risk(4.04) == "about 4.0 times the average image in the training data"
    assert describe_relative_risk(26.4) == "about 26 times the average image in the training data"
