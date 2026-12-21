import numpy as np
from sklearn.metrics import roc_auc_score

from retinavasc.calibration import (IsotonicCalibrator, PlattCalibrator, expected_calibration_error,
                                    from_dict)


def _overconfident_scores(n=400, seed=0):
    # Scores that rank well but are far too high for negatives, like a model trained with a large pos_weight.
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.1).astype(int)
    p = 1 / (1 + np.exp(-(rng.normal(0, 1, n) + 2.5 * y + 1.0)))
    return y, p


def test_platt_keeps_auroc_and_stays_in_unit_interval():
    y, p = _overconfident_scores()
    cal = PlattCalibrator().fit(p, y)
    q = cal.predict(np.concatenate([p, [0.0, 1.0]]))  # exact 0 and 1 must not break the logit
    assert np.all((q >= 0) & (q <= 1)) and np.all(np.isfinite(q))
    assert abs(roc_auc_score(y, q[:-2]) - roc_auc_score(y, p)) < 1e-12  # monotone, so ranking unchanged
    assert expected_calibration_error(y, q[:-2]) < expected_calibration_error(y, p)
    # Round trip through the saved form gives the same probabilities.
    assert np.allclose(from_dict(cal.to_dict()).predict(p), q[:-2])


def test_isotonic_stays_in_unit_interval_and_round_trips():
    y, p = _overconfident_scores(seed=1)
    cal = IsotonicCalibrator().fit(p, y)
    q = cal.predict(np.array([-0.5, 0.0, 0.3, 1.0, 1.5]))  # out-of-range inputs are clipped
    assert np.all((q >= 0) & (q <= 1))
    assert np.allclose(from_dict(cal.to_dict()).predict(p), cal.predict(p))


def test_ece_is_zero_when_rates_match_predictions():
    y = np.array([0, 0, 0, 1] * 25)
    p = np.full(len(y), 0.25)
    assert expected_calibration_error(y, p) < 1e-12
