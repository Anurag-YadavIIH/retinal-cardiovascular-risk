"""SHAP explanations for the biomarker (tabular) model: which biomarkers drive risk?"""
from __future__ import annotations

import pandas as pd


def shap_summary(model, X: pd.DataFrame, out_png: str | None = None):
    import matplotlib.pyplot as plt
    import shap

    explainer = shap.Explainer(model.predict_proba, X)
    values = explainer(X)[..., 1]  # positive class
    shap.plots.beeswarm(values, show=False)
    if out_png:
        plt.tight_layout()
        plt.savefig(out_png, dpi=150)
        plt.close()
    return values
