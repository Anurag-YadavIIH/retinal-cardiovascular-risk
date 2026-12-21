import numpy as np

from retinavasc.combine import and_rule, rank_mean, rule_metrics, youden_threshold


def test_and_rule_needs_both_models():
    p_vessel = np.array([0.9, 0.9, 0.1, 0.1, 0.5])
    p_image = np.array([0.9, 0.1, 0.9, 0.1, 0.5])
    # Only the first image is above both thresholds; scores equal to a threshold count as positive.
    assert and_rule(p_vessel, 0.5, p_image, 0.5).tolist() == [1, 0, 0, 0, 1]
    assert and_rule(p_vessel, 0.6, p_image, 0.5).tolist() == [1, 0, 0, 0, 0]


def test_youden_threshold_separates_perfectly_separable_scores():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.7, 0.8])
    t = youden_threshold(y, p)
    assert 0.3 < t <= 0.7
    assert ((p >= t).astype(int) == y).all()


def test_rule_metrics_and_rank_mean():
    m = rule_metrics([1, 1, 0, 0, 0], [1, 0, 0, 0, 1])
    assert (m["tp"], m["fn"], m["tn"], m["fp"]) == (1, 1, 2, 1)
    assert m["sensitivity"] == 0.5 and abs(m["specificity"] - 2 / 3) < 1e-12
    assert m["accuracy"] == 0.6
    # Rank scaling ignores the scale of each model's scores.
    r = rank_mean([0.01, 0.02, 0.03], [10.0, 30.0, 20.0])
    assert np.allclose(r, [(1 / 3 + 1 / 3) / 2, (2 / 3 + 1) / 2, (1 + 2 / 3) / 2])
