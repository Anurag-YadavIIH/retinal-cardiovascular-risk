"""Evaluation metrics for a binary risk-factor classifier."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss,
                             f1_score, roc_auc_score)


def binary_metrics(y_true, y_prob, threshold: float = 0.5) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    out = {"n": int(len(y_true)), "prevalence": float(y_true.mean()) if len(y_true) else float("nan")}
    if len(np.unique(y_true)) == 2:
        out["auroc"] = float(roc_auc_score(y_true, y_prob))
        out["auprc"] = float(average_precision_score(y_true, y_prob))
    else:
        out["auroc"] = out["auprc"] = float("nan")
    out["balanced_acc"] = float(balanced_accuracy_score(y_true, y_pred))
    out["f1"] = float(f1_score(y_true, y_pred, zero_division=0))
    out["brier"] = float(brier_score_loss(y_true, y_prob))
    return out


def bootstrap_ci(y_true, y_prob, metric=roc_auc_score, n: int = 1000, seed: int = 0,
                 groups=None) -> tuple[float, float]:
    """95% bootstrap CI. Report this: small test sets make single numbers misleading.

    Pass `groups` (e.g. patient IDs) for a cluster bootstrap: whole patients are
    resampled, so both eyes stay together. Without it, the two eyes of a patient
    are treated as independent and the interval comes out too narrow.
    """
    rng = np.random.default_rng(seed)
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    if groups is not None:
        groups = np.asarray(groups)
        uniq, inv = np.unique(groups, return_inverse=True)
        members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    stats = []
    for _ in range(n):
        if groups is None:
            idx = rng.integers(0, len(y_true), len(y_true))
        else:
            idx = np.concatenate([members[g] for g in rng.integers(0, len(uniq), len(uniq))])
        if len(np.unique(y_true[idx])) < 2:
            continue
        stats.append(metric(y_true[idx], y_prob[idx]))
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def patient_level(patient_ids, y_true, y_prob) -> tuple[np.ndarray, np.ndarray]:
    """Average predicted risk over a patient's images; label = max (labels are per patient)."""
    import pandas as pd

    g = pd.DataFrame({"pid": np.asarray(patient_ids), "y": np.asarray(y_true), "p": np.asarray(y_prob)}).groupby("pid")
    return g["y"].max().to_numpy(), g["p"].mean().to_numpy()


def evaluate_predictions(patient_ids, y_true, y_prob, ci: bool = True) -> dict:
    """The one evaluation used everywhere (tabular, image, fusion), so results line up:
    image-level metrics, patient-bootstrap AUROC CI, and patient-level AUROC."""
    y_true = np.asarray(y_true).astype(int)
    res = binary_metrics(y_true, y_prob)
    if len(np.unique(y_true)) == 2:
        if ci:
            res["auroc_95ci"] = bootstrap_ci(y_true, y_prob, groups=patient_ids)
        py, pp = patient_level(patient_ids, y_true, y_prob)
        res["patient_auroc"] = float(roc_auc_score(py, pp))
        res["n_pos_patients"] = int(py.sum())
    return res


def paired_auroc_diff(y_true, p_model, p_base, groups, n: int = 2000, seed: int = 0):
    """AUROC(model) - AUROC(base) on the SAME images, with a patient-level paired bootstrap.
    Returns (mean difference, 2.5th pct, 97.5th pct, share of resamples with difference <= 0)."""
    rng = np.random.default_rng(seed)
    y_true, p_model, p_base = np.asarray(y_true), np.asarray(p_model), np.asarray(p_base)
    uniq, inv = np.unique(np.asarray(groups), return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    d = []
    for _ in range(n):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(uniq), len(uniq))])
        if y_true[idx].min() == y_true[idx].max():
            continue
        d.append(roc_auc_score(y_true[idx], p_model[idx]) - roc_auc_score(y_true[idx], p_base[idx]))
    d = np.asarray(d)
    return float(d.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float((d <= 0).mean())
