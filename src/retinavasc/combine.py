"""Combining two models, as in Prasad et al. 2024: "risk" only if BOTH the vessel
(biomarker) model and the image model say risk (an AND rule).

Thresholds are chosen on the validation split (Youden's J) and then applied unchanged
to the test split. A continuous version (mean of the two rank-scaled scores) gives the
combination an AUROC, so it can be compared with the single models on equal terms.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_curve


def youden_threshold(y_true, y_prob) -> float:
    """Threshold that maximises sensitivity + specificity - 1 (Youden's J).
    A score counts as positive when score >= threshold."""
    fpr, tpr, thr = roc_curve(np.asarray(y_true).astype(int), np.asarray(y_prob, dtype=float))
    j = tpr - fpr
    j[~np.isfinite(thr)] = -np.inf  # roc_curve's first threshold is +inf (nobody positive)
    return float(thr[int(np.argmax(j))])


def and_rule(p_a, t_a: float, p_b, t_b: float) -> np.ndarray:
    """1 where both scores reach their thresholds, else 0."""
    return ((np.asarray(p_a) >= t_a) & (np.asarray(p_b) >= t_b)).astype(int)


def rank_mean(p_a, p_b) -> np.ndarray:
    """Mean of the two scores after rank-scaling each to (0, 1]. Puts models with
    different score scales on an equal footing; uses no labels."""
    p_a, p_b = np.asarray(p_a, dtype=float), np.asarray(p_b, dtype=float)
    return (rankdata(p_a) / len(p_a) + rankdata(p_b) / len(p_b)) / 2


def rule_metrics(y_true, y_pred) -> dict:
    """Sensitivity, specificity, accuracy and balanced accuracy of a yes/no rule."""
    y, yp = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    tp, fn = int(((yp == 1) & (y == 1)).sum()), int(((yp == 0) & (y == 1)).sum())
    tn, fp = int(((yp == 0) & (y == 0)).sum()), int(((yp == 1) & (y == 0)).sum())
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    return {"tp": tp, "fn": fn, "tn": tn, "fp": fp, "sensitivity": sens, "specificity": spec,
            "accuracy": (tp + tn) / len(y), "balanced_accuracy": (sens + spec) / 2}
