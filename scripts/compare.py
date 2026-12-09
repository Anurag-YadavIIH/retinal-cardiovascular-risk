"""Build the results table: every model scored on the same test patients.

Reads
  outputs/tabular/holdout_predictions.csv   (from train_tabular.py)
  outputs/<run>/test_predictions.csv        (from evaluate.py, one per image/fusion run)

For each model it reports AUROC with a patient-bootstrap 95% CI, patient-level
AUROC, and the PAIRED difference against the age_sex_only baseline: the same
bootstrap resample of patients is used for both models, which is the right test
when two models are scored on the same people.

Output: outputs/comparison.csv (+ printed table)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from retinavasc.config import load_config
from retinavasc.metrics import evaluate_predictions, paired_auroc_diff as paired_diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--baseline", default="age_sex_only")
    args = ap.parse_args()
    cfg = load_config(args.config)
    label = cfg.data.label
    out = Path(cfg.paths.output_dir)

    tab_path = out / "tabular" / "holdout_predictions.csv"
    if not tab_path.exists():
        raise SystemExit(f"Missing {tab_path}. Run scripts/train_tabular.py first.")
    df = pd.read_csv(tab_path)
    models = [c[2:] for c in df.columns if c.startswith("p_")]

    for f in sorted(out.glob("*/test_predictions.csv")):
        run = f.parent.name
        img = pd.read_csv(f, usecols=["image_path", "prob"]).rename(columns={"prob": f"p_{run}"})
        df = df.merge(img, on="image_path", how="left")
        models.append(run)

    missing = {m: int(df[f"p_{m}"].isna().sum()) for m in models if df[f"p_{m}"].isna().any()}
    if missing:
        print(f"[warn] some test images lack predictions {missing}; comparing on images every model scored")
        df = df.dropna(subset=[f"p_{m}" for m in models]).reset_index(drop=True)

    y, g = df[label].to_numpy().astype(int), df["patient_id"].to_numpy()
    rows = []
    for m in models:
        r = evaluate_predictions(g, y, df[f"p_{m}"].to_numpy())
        row = {"model": m, "auroc": r["auroc"], "ci_low": r["auroc_95ci"][0], "ci_high": r["auroc_95ci"][1],
               "auprc": r["auprc"], "patient_auroc": r["patient_auroc"]}
        if m != args.baseline and args.baseline in models:
            d, lo, hi, p = paired_diff(y, df[f"p_{m}"].to_numpy(), df[f"p_{args.baseline}"].to_numpy(), g)
            row.update({"diff_vs_base": d, "diff_low": lo, "diff_high": hi, "p_diff_le_0": p})
        rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(out / "comparison.csv", index=False)

    n_pos = int(pd.Series(y).groupby(g).max().sum())
    print(f"\nTest split: {len(df)} images, {df['patient_id'].nunique()} patients, {n_pos} positive")
    print(f"{'model':28s} {'AUROC':>6s} {'95% CI':>15s} {'pt AUROC':>8s}   vs {args.baseline}")
    for r in res.itertuples():
        diff = (f"{r.diff_vs_base:+.3f} [{r.diff_low:+.3f}, {r.diff_high:+.3f}]"
                if hasattr(r, "diff_vs_base") and r.diff_vs_base == r.diff_vs_base else "")
        print(f"{r.model:28s} {r.auroc:6.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}] {r.patient_auroc:8.3f}   {diff}")
    print(f"Saved {out / 'comparison.csv'}")
    print("Note: with ~15 positive test patients these intervals are wide; the CV results "
          "in outputs/tabular/cv_results.json are the steadier estimate for the tabular models.")


if __name__ == "__main__":
    main()
