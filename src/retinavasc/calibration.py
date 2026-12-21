"""Probability calibration for the image model (Phase 8).

The image model's scores rank well but are not probabilities: it was trained with a
large positive-class weight, so negative images average about 0.20. Calibration maps
scores to probabilities on the validation split, without retraining.

  * Platt scaling: logistic regression on the logit of the score. Monotone increasing,
    so AUROC is unchanged; two parameters, so it suits a small validation set.
  * Isotonic regression: a free monotone step function. More flexible, but with few
    positives it can overfit, and its ties can change AUROC slightly.
"""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

EPS = 1e-6


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


class PlattCalibrator:
    def fit(self, p, y):
        # Large C = practically no regularisation: the two parameters are the whole model.
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p)[:, None], np.asarray(y).astype(int))
        self.a, self.b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        return self

    def predict(self, p) -> np.ndarray:
        return 1 / (1 + np.exp(-(self.a * _logit(p) + self.b)))

    def to_dict(self) -> dict:
        return {"method": "platt", "a": self.a, "b": self.b,
                "formula": "p_cal = 1 / (1 + exp(-(a * logit(p) + b))), p clipped to [1e-6, 1 - 1e-6]"}


class IsotonicCalibrator:
    def fit(self, p, y):
        self.iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(
            np.asarray(p, dtype=float), np.asarray(y).astype(int))
        return self

    def predict(self, p) -> np.ndarray:
        return self.iso.predict(np.asarray(p, dtype=float))

    def to_dict(self) -> dict:
        return {"method": "isotonic", "x": self.iso.X_thresholds_.tolist(), "y": self.iso.y_thresholds_.tolist(),
                "formula": "p_cal = linear interpolation of (x, y), clipped at the ends"}


def from_dict(d: dict):
    """Rebuild a calibrator saved with to_dict()."""
    if d["method"] == "platt":
        c = PlattCalibrator()
        c.a, c.b = d["a"], d["b"]
        return c
    c = IsotonicCalibrator()
    c.iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(d["x"], d["y"])
    return c


def expected_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    """ECE with equal-width bins on [0, 1]: the bin-size-weighted mean of
    |mean predicted probability - observed positive rate|."""
    y, p = np.asarray(y_true).astype(float), np.asarray(y_prob, dtype=float)
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(ece)


def reliability_bins(y_true, y_prob, n_bins: int = 10):
    """Per non-empty bin: mean predicted probability, observed rate and count."""
    y, p = np.asarray(y_true).astype(float), np.asarray(y_prob, dtype=float)
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    rows = [(p[idx == b].mean(), y[idx == b].mean(), int((idx == b).sum())) for b in range(n_bins) if (idx == b).any()]
    return np.array(rows) if rows else np.empty((0, 3))
