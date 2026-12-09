import pandas as pd

from retinavasc.data.odir import split_by_patient
from retinavasc.metrics import binary_metrics


def test_split_has_no_patient_leakage():
    df = pd.DataFrame({"patient_id": [i // 2 for i in range(200)], "H": [i % 3 == 0 for i in range(200)]})
    out = split_by_patient(df, 0.15, 0.15, seed=0)
    per_patient = out.groupby("patient_id")["split"].nunique()
    assert (per_patient == 1).all()
    assert set(out["split"]) == {"train", "val", "test"}


def test_stratified_split_balances_rare_label():
    # 1000 patients x 2 eyes, ~3% positive patients, like H in ODIR.
    pid = [i // 2 for i in range(2000)]
    df = pd.DataFrame({"patient_id": pid, "H": [int(p % 33 == 0) for p in pid]})
    out = split_by_patient(df, 0.15, 0.15, seed=0, label="H")
    assert (out.groupby("patient_id")["split"].nunique() == 1).all()
    prev = out.groupby("split")["H"].mean()
    assert prev.max() - prev.min() < 0.01


def test_binary_metrics_perfect():
    m = binary_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert m["auroc"] == 1.0 and m["balanced_acc"] == 1.0


def test_cluster_bootstrap_is_wider_than_image_bootstrap():
    import numpy as np
    from retinavasc.metrics import bootstrap_ci

    rng = np.random.default_rng(0)
    y_pat = rng.random(150) < 0.3
    p_pat = rng.random(150) * 0.5 + 0.3 * y_pat
    y, p, g = np.repeat(y_pat, 2), np.repeat(p_pat, 2), np.repeat(np.arange(150), 2)  # two identical eyes
    lo_i, hi_i = bootstrap_ci(y, p, n=300)
    lo_c, hi_c = bootstrap_ci(y, p, n=300, groups=g)
    assert (hi_c - lo_c) > (hi_i - lo_i)
