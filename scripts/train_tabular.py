"""Step 3: biomarker-only baseline (logistic regression + gradient boosting).

This answers: how much signal is in the interpretable vessel biomarkers alone?
Always compare your deep model against this.

Two evaluations are run:
  * Holdout: fit on train+val, score on the fixed test split. Directly comparable
    with the image models, which are scored on the same test split.
  * Cross-validation (--cv 5, the default): patient-grouped, label-stratified
    K-fold over ALL images. With only ~100 hypertensive patients in ODIR, the
    test split holds ~14 of them, so CV is the more trustworthy estimate.

CIs use a patient-level (cluster) bootstrap. Patient-level AUROC averages the
predicted risk over a patient's eyes, matching how H is labelled (per patient).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from retinavasc.config import load_config
from retinavasc.biomarkers.automorph import CORE_FEATURES, missing_by_label
from retinavasc.data.odir import patient_folds
from retinavasc.metrics import evaluate_predictions

DEMO = ["age", "sex_male"]


def logreg():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=1000, class_weight="balanced"))


def gboost():
    # Median-impute first. Left to itself, gradient boosting gives NaN its own
    # branch, and on ODIR "biomarkers missing" (hazy image) is mostly cataract and
    # other non-H disease, so the model would learn image quality, not vessels.
    return make_pipeline(SimpleImputer(strategy="median"),
                         HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, class_weight="balanced"))


def score(df: pd.DataFrame, prob, label: str) -> dict:
    return evaluate_predictions(df["patient_id"].to_numpy(), df[label].to_numpy(), prob)


def build_runs(df: pd.DataFrame, cfg, with_automorph: bool = False) -> dict:
    # Classical biomarkers from vessels.py (kept separate from AutoMorph so earlier results stay comparable).
    biomarkers = [c for c in cfg.fusion.tabular_features if c in df.columns and c not in DEMO]
    demo = [c for c in DEMO if c in df.columns]
    runs = {
        # Confounder check: does the retina add anything beyond age and sex?
        "age_sex_only": (logreg, demo),
        "biomarkers_only": (logreg, biomarkers),
        "logreg": (logreg, biomarkers + demo),
        "gboost": (gboost, biomarkers + demo),
    }
    # AutoMorph (Phase 3b): the paper's key features, AVR and disc-normalised CRAE/CRVE in zone B.
    # Off by default: AutoMorph ran on a case-control subsample, so AVR is missing for ~82% of H-
    # images but ~33% of H+. After imputation "missing" acts as a proxy for H-, which inflates these
    # rows (classical_plus_avr reached 0.777 in CV vs gboost 0.651). The valid test is the
    # complete-case analysis in scripts/analyze_automorph.py.
    core = [c for c in CORE_FEATURES if c in df.columns] if with_automorph else []
    if core:
        runs["avr_calibre_only"] = (logreg, core)                    # Prasad et al.'s headline claim, on its own
        runs["avr_calibre_age_sex"] = (logreg, core + demo)
        runs["classical_plus_avr"] = (gboost, biomarkers + core + demo)
    return runs


def run_holdout(df, runs, label):
    tr, te = df[df.split.isin(["train", "val"])], df[df.split == "test"]
    results, fitted = {}, {}
    preds = te[["image_path", "patient_id", label]].copy()
    for name, (make, cols) in runs.items():
        m = make().fit(tr[cols], tr[label])
        p = m.predict_proba(te[cols])[:, 1]
        results[name] = score(te, p, label)
        fitted[name] = m
        preds[f"p_{name}"] = p
    return results, fitted, preds


def run_cv(df, runs, label, k: int, seed: int):
    fold_id = patient_folds(df["patient_id"], df[label], k, seed)
    folds = [(np.flatnonzero(fold_id != f), np.flatnonzero(fold_id == f)) for f in range(k)]
    results, oof_all = {}, pd.DataFrame({"patient_id": df["patient_id"], label: df[label]})
    for name, (make, cols) in runs.items():
        oof = np.zeros(len(df))
        fold_auc = []
        for tr_idx, te_idx in folds:
            tr, te = df.iloc[tr_idx], df.iloc[te_idx]
            p = make().fit(tr[cols], tr[label]).predict_proba(te[cols])[:, 1]
            oof[te_idx] = p
            if te[label].nunique() == 2:
                fold_auc.append(roc_auc_score(te[label], p))
        res = score(df, oof, label)  # pooled out-of-fold predictions
        res["fold_auroc_mean"] = float(np.mean(fold_auc))
        res["fold_auroc_sd"] = float(np.std(fold_auc))
        results[name] = res
        oof_all[f"p_{name}"] = oof
    return results, oof_all


def print_table(title: str, results: dict):
    print(f"\n{title}")
    print(f"{'model':22s} {'AUROC':>6s} {'95% CI (patient bootstrap)':>27s} {'AUPRC':>6s} {'patient AUROC':>13s}")
    for name, r in results.items():
        ci = r.get("auroc_95ci", (float("nan"), float("nan")))
        print(f"{name:22s} {r['auroc']:6.3f} {f'[{ci[0]:.3f}, {ci[1]:.3f}]':>27s} "
              f"{r['auprc']:6.3f} {r.get('patient_auroc', float('nan')):13.3f}"
              + (f"   folds {r['fold_auroc_mean']:.3f} +/- {r['fold_auroc_sd']:.3f}" if "fold_auroc_mean" in r else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--shap", action="store_true", help="save a SHAP beeswarm plot")
    ap.add_argument("--cv", type=int, default=5, help="number of CV folds (0 = holdout only)")
    ap.add_argument("--with-automorph", action="store_true",
                    help="also fit AutoMorph models on all images (biased by label-dependent missingness; "
                         "use scripts/analyze_automorph.py for the valid complete-case result)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    label = cfg.data.label

    df = pd.read_csv(Path(cfg.paths.processed_dir) / "metadata_biomarkers.csv").reset_index(drop=True)
    runs = build_runs(df, cfg, with_automorph=args.with_automorph)
    miss = missing_by_label(df, label)
    if len(miss):
        print("AutoMorph AVR missing, share by label:", miss.round(3).to_dict(),
              "(a big gap means 'missing' carries label information; models impute first)")
        if not args.with_automorph:
            print("AutoMorph models skipped (see scripts/analyze_automorph.py); --with-automorph to include them")
    out_dir = Path(cfg.paths.output_dir) / "tabular"
    out_dir.mkdir(parents=True, exist_ok=True)

    holdout, fitted, te = run_holdout(df, runs, label)
    te.to_csv(out_dir / "holdout_predictions.csv", index=False)  # used by scripts/compare.py
    n_pos = holdout["logreg"].get("n_pos_patients", "?")
    print_table(f"HOLDOUT test split ({len(te)} images, {n_pos} positive patients)", holdout)
    out = {"features": {k: v[1] for k, v in runs.items()}, **holdout}
    (out_dir / "results.json").write_text(json.dumps(out, indent=2))
    print(f"Saved {out_dir / 'results.json'}")

    if args.cv and args.cv > 1:
        cv, oof = run_cv(df, runs, label, args.cv, cfg.seed)
        n_pos = cv["logreg"].get("n_pos_patients", "?")
        print_table(f"{args.cv}-FOLD CV, out-of-fold over all {len(df)} images ({n_pos} positive patients)", cv)
        (out_dir / "cv_results.json").write_text(json.dumps({"folds": args.cv, **cv}, indent=2))
        oof.to_csv(out_dir / "cv_oof_predictions.csv", index=False)
        print(f"Saved {out_dir / 'cv_results.json'} and cv_oof_predictions.csv")

    if args.shap:
        from retinavasc.explain.shap_tabular import shap_summary

        cols = runs["gboost"][1]
        test_rows = df[df.split == "test"]
        shap_summary(fitted["gboost"], test_rows[cols].sample(min(200, len(test_rows)), random_state=0), str(out_dir / "shap.png"))
        print(f"Saved {out_dir / 'shap.png'}")


if __name__ == "__main__":
    main()
