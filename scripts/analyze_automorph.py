"""Phase 3b analysis: do AutoMorph's artery/vein features separate H+ from H-?

Prasad et al. 2024 report that CRAE, AVR and mean arteriole width discriminate
cardiovascular patients. This tests the ODIR version of that claim with:

  1. Coverage: how many images got valid features, by label. AutoMorph's quality
     step rejects more H- images (cataract, haze), so "missing" carries label
     information. Everything below is therefore COMPLETE-CASE: only images with
     valid core features, so a model cannot score points just from missingness.
  2. Patient-level group means (H+ vs H-) for each core feature.
  3. Univariate AUROC per feature, in the direction expected from hypertension
     (lower AVR, lower CRAE/disc = more H). Patient-bootstrap CIs.
  4. 5-fold patient-grouped CV: age+sex vs AutoMorph core vs core+age+sex, with a
     paired comparison against age+sex on the same patients.

Works on the full set or the case-control subsample (AUROC does not depend on
prevalence). Needs metadata_biomarkers.csv produced with
  python scripts/extract_biomarkers.py --automorph <Macular_Features.csv or Macular_Zone_B_Measurement.csv>
Output: outputs/automorph/analysis.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from retinavasc.biomarkers.automorph import CORE_FEATURES
from retinavasc.config import load_config
from retinavasc.data.odir import patient_folds
from retinavasc.metrics import evaluate_predictions, paired_auroc_diff

DEMO = ["age", "sex_male"]
# Expected direction in hypertension: arteriolar narrowing lowers CRAE and AVR.
DIRECTION = {"am_AVR_Knudtson_zone_b": -1, "am_CRAE_Knudtson_zone_b_per_disc": -1,
             "am_CRVE_Knudtson_zone_b_per_disc": 1}


def logreg():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=1000, class_weight="balanced"))


def cv_predict(df, cols, label, k, seed):
    folds = patient_folds(df["patient_id"], df[label], k, seed)
    oof = np.zeros(len(df))
    for f in range(k):
        tr, te = folds != f, folds == f
        oof[te] = logreg().fit(df.loc[tr, cols], df.loc[tr, label]).predict_proba(df.loc[te, cols])[:, 1]
    return oof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--cv", type=int, default=5)
    args = ap.parse_args()
    cfg = load_config(args.config)
    label = cfg.data.label
    df = pd.read_csv(Path(cfg.paths.processed_dir) / "metadata_biomarkers.csv")
    core = [c for c in CORE_FEATURES if c in df.columns]
    if not core:
        raise SystemExit("No AutoMorph core features. Run extract_biomarkers.py --automorph <csv> first.")
    res = {}

    # 1. coverage (only images that were sent to AutoMorph have an am_ column value or a disc diameter)
    sent = df[[c for c in df.columns if c.startswith("am_")]].notna().any(axis=1) | df.get(
        "am_disc_diameter", pd.Series(False, index=df.index)).notna()
    valid = df[core].notna().all(axis=1)
    cov = df.assign(sent=sent, valid=valid).groupby(label)[["sent", "valid"]].sum().astype(int)
    res["coverage"] = {str(k): v for k, v in cov.to_dict(orient="index").items()}
    cc = df[valid].reset_index(drop=True)
    n_pos_pat = int(cc.groupby("patient_id")[label].max().sum())
    print(f"Complete cases: {len(cc)} images, {cc['patient_id'].nunique()} patients, {n_pos_pat} H+ patients")
    print("Images with all core features, by label:", cov["valid"].to_dict())
    if n_pos_pat < 10:
        print("[warn] fewer than 10 H+ patients with features; treat everything below as a pilot.")

    # 2. patient-level means
    pat = cc.groupby("patient_id").agg({**{c: "mean" for c in core}, label: "max"})
    means = pat.groupby(label)[core].agg(["mean", "std"]).round(4)
    res["patient_means"] = {f"{c}|{s}": {str(k): v for k, v in means[(c, s)].items()} for c, s in means.columns}
    print("\nPatient-level mean (std) by label:")
    for c in core:
        m0, m1 = means.loc[0, (c, "mean")], means.loc[1, (c, "mean")]
        print(f"  {c:36s} H- {m0:.4f} ({means.loc[0, (c, 'std')]:.4f})   H+ {m1:.4f} ({means.loc[1, (c, 'std')]:.4f})")

    # 3. univariate AUROC in the expected direction
    pids, y = cc["patient_id"].to_numpy(), cc[label].to_numpy()
    print("\nUnivariate AUROC (direction expected in hypertension; 0.5 = no signal, <0.5 = opposite direction)")
    res["univariate"] = {}
    for c in core:
        # percentile rank keeps AUROC identical and gives a 0..1 score the shared evaluator accepts
        score = rankdata(DIRECTION.get(c, 1) * cc[c].to_numpy()) / len(cc)
        r = evaluate_predictions(pids, y, score)
        res["univariate"][c] = r
        sign = "lower" if DIRECTION.get(c, 1) < 0 else "higher"
        print(f"  {c:36s} ({sign} = H+)  AUROC {r['auroc']:.3f} [{r['auroc_95ci'][0]:.3f}, {r['auroc_95ci'][1]:.3f}]"
              f"  patient {r['patient_auroc']:.3f}")

    # 4. CV models on complete cases
    demo = [c for c in DEMO if c in cc.columns]
    runs = {"age_sex_only": demo, "automorph_core": core, "automorph_core_age_sex": core + demo}
    preds = {k: cv_predict(cc, cols, label, args.cv, cfg.seed) for k, cols in runs.items()}
    res["cv"] = {}
    print(f"\n{args.cv}-fold patient-grouped CV on complete cases")
    for k, p in preds.items():
        r = evaluate_predictions(pids, y, p)
        if k != "age_sex_only":
            d, lo, hi, pr = paired_auroc_diff(y, p, preds["age_sex_only"], pids)
            r.update({"diff_vs_age_sex": d, "diff_95ci": [lo, hi], "p_diff_le_0": pr})
        res["cv"][k] = r
        extra = (f"   vs age_sex {r['diff_vs_age_sex']:+.3f} [{r['diff_95ci'][0]:+.3f}, {r['diff_95ci'][1]:+.3f}]"
                 if "diff_vs_age_sex" in r else "")
        print(f"  {k:24s} AUROC {r['auroc']:.3f} [{r['auroc_95ci'][0]:.3f}, {r['auroc_95ci'][1]:.3f}]"
              f"  patient {r['patient_auroc']:.3f}{extra}")

    out = Path(cfg.paths.output_dir) / "automorph"
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.json").write_text(json.dumps(res, indent=2, default=float))
    print(f"\nSaved {out / 'analysis.json'}")


if __name__ == "__main__":
    main()
