"""Build the results table: every model scored on the same test patients.

Reads
  outputs/tabular/holdout_predictions.csv   (from train_tabular.py)
  outputs/<run>/test_predictions.csv        (from evaluate.py, one per image/fusion run)

For each model it reports AUROC with a patient-bootstrap 95% CI, patient-level
AUROC, and the PAIRED difference against the age_sex_only baseline: the same
bootstrap resample of patients is used for both models, which is the right test
when two models are scored on the same people.

It also adds the combination rule of Prasad et al. 2024: "risk" only if BOTH the
vessel model (gboost) and the image model say risk. For a fair rule, gboost is refit
on the train split only (the holdout gboost above was fit on train+val), and each
model's threshold is picked on the val split (Youden's J), never on test. The image
model's val scores come from `evaluate.py --split val`. A continuous version (mean of
the two rank-scaled scores, row `and_rule_rankmean`) gets an AUROC and a paired diff
against the image model.

Output: outputs/comparison.csv, outputs/and_rule.json (+ printed tables)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from retinavasc.combine import and_rule, rank_mean, rule_metrics, youden_threshold
from retinavasc.config import load_config
from retinavasc.metrics import bootstrap_ci, evaluate_predictions, paired_auroc_diff as paired_diff


def train_only_gboost(cfg, label: str) -> pd.DataFrame:
    """gboost fit on the train split only, scored on val and test (image_path, split, p_gboost_train)."""
    from train_tabular import build_runs  # scripts/ is on sys.path when this file runs as a script

    df = pd.read_csv(Path(cfg.paths.processed_dir) / "metadata_biomarkers.csv")
    make, cols = build_runs(df, cfg)["gboost"]
    model = make().fit(df.loc[df.split == "train", cols], df.loc[df.split == "train", label])
    ev = df[df.split.isin(["val", "test"])]
    return ev[["image_path", "split", label]].assign(p_gboost_train=model.predict_proba(ev[cols])[:, 1])


def and_rule_section(cfg, label: str, out: Path, df: pd.DataFrame, image_run: str):
    """Fit thresholds on val, apply the AND rule to the test images in df. Returns the
    continuous score for df's rows (or None if the image model's val scores are missing)."""
    val_path = out / image_run / "val_predictions.csv"
    if not val_path.exists():
        print(f"\n[skip] AND rule: {val_path} missing. Run: python scripts/evaluate.py "
              f"--checkpoint {out / image_run / 'best.pt'} --split val")
        return None
    gb = train_only_gboost(cfg, label)
    val = gb[gb.split == "val"].merge(pd.read_csv(val_path, usecols=["image_path", "prob"]), on="image_path")
    t_gb = youden_threshold(val[label], val["p_gboost_train"])
    t_img = youden_threshold(val[label], val["prob"])

    te = df[["image_path", "patient_id", label, f"p_{image_run}"]].merge(
        gb.loc[gb.split == "test", ["image_path", "p_gboost_train"]], on="image_path", how="left")
    assert te["p_gboost_train"].notna().all() and len(te) == len(df)
    y, g = te[label].to_numpy().astype(int), te["patient_id"].to_numpy()
    p_gb, p_img = te["p_gboost_train"].to_numpy(), te[f"p_{image_run}"].to_numpy()

    def sens(yt, yp):
        return ((yp == 1) & (yt == 1)).sum() / (yt == 1).sum()

    def spec(yt, yp):
        return ((yp == 0) & (yt == 0)).sum() / (yt == 0).sum()

    def acc(yt, yp):
        return (yp == yt).mean()

    rules = {"gboost_alone": (p_gb >= t_gb).astype(int), "image_alone": (p_img >= t_img).astype(int),
             "and_rule": and_rule(p_gb, t_gb, p_img, t_img)}
    res = {"thresholds_from_val": {"gboost_train_only": t_gb, image_run: t_img},
           "n_val_images": int(len(val)), "n_test_images": int(len(te)), "n_test_pos_images": int(y.sum())}
    print(f"\nAND rule (Prasad et al. 2024): risk only if gboost AND {image_run} are above their val-chosen "
          f"(Youden) thresholds\n  thresholds from val ({len(val)} images): gboost (train only) {t_gb:.3f}, "
          f"image {t_img:.3f}\n  test: {len(te)} images, {int(y.sum())} positive images, "
          f"{int(pd.Series(y).groupby(g).max().sum())} positive patients (95% CIs: patient bootstrap)")
    print(f"  {'rule':14s} {'sensitivity':>22s} {'specificity':>22s} {'accuracy':>22s} {'bal. acc':>8s}")
    for name, pred in rules.items():
        m = rule_metrics(y, pred)
        cis = {k: bootstrap_ci(y, pred, metric=f, groups=g) for k, f in
               [("sensitivity", sens), ("specificity", spec), ("accuracy", acc)]}
        m.update({f"{k}_95ci": v for k, v in cis.items()})
        res[name] = m
        cell = lambda k: f"{m[k]:.3f} [{cis[k][0]:.3f}, {cis[k][1]:.3f}]"  # noqa: E731
        print(f"  {name:14s} {cell('sensitivity'):>22s} {cell('specificity'):>22s} {cell('accuracy'):>22s} "
              f"{m['balanced_accuracy']:8.3f}")

    cont = rank_mean(p_gb, p_img)
    d, lo, hi, ple0 = paired_diff(y, cont, p_img, g)
    r = evaluate_predictions(g, y, cont)
    res["and_rule_rankmean"] = {"auroc": r["auroc"], "auroc_95ci": r["auroc_95ci"],
                                "patient_auroc": r["patient_auroc"],
                                f"diff_vs_{image_run}": [d, lo, hi], "p_diff_le_0": ple0}
    print(f"  continuous (mean of rank-scaled scores): AUROC {r['auroc']:.3f} "
          f"[{r['auroc_95ci'][0]:.3f}, {r['auroc_95ci'][1]:.3f}], vs {image_run} {d:+.3f} [{lo:+.3f}, {hi:+.3f}]"
          f" (share of resamples <= 0: {ple0:.2f})")
    print("  Note: the test split is imbalanced (about 3% positive), so accuracy mostly reflects "
          "specificity; the paper's 85% was on a balanced set, so balanced accuracy is the closer comparison.")
    (out / "and_rule.json").write_text(json.dumps(res, indent=2))
    print(f"Saved {out / 'and_rule.json'}")
    return cont


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--baseline", default="age_sex_only")
    ap.add_argument("--image-run", default="efficientnet_b0_image_H",
                    help="image model used in the AND rule (needs its val_predictions.csv)")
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

    and_res = None
    if args.image_run in models:
        and_res = and_rule_section(cfg, label, out, df, args.image_run)
        if and_res is not None:
            df["p_and_rule_rankmean"] = and_res
            models.append("and_rule_rankmean")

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
