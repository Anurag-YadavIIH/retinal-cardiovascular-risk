"""Phase 8, step 1: calibrate the image model's probabilities (no retraining).

Fits Platt scaling and isotonic regression on the VALIDATION predictions
(`evaluate.py --split val`), applies both to the test predictions, and reports Brier
score, expected calibration error (ECE, 10 equal-width bins) and AUROC before and after,
each with a patient-bootstrap 95% CI.

Which calibrator is saved is decided on validation data only: patient-grouped 5-fold
cross-validation inside val compares out-of-fold Brier scores, and isotonic is chosen
only if its Brier advantage over Platt has a paired-bootstrap 95% CI entirely below 0.
Otherwise Platt (two parameters, safer with 15 positive validation patients). Test
results for both are shown for transparency, not used for the choice.

Outputs: outputs/<run>/calibrator.json, outputs/<run>/calibration.json,
         docs/figures/calibration_test.png (reliability diagram, before vs after)
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import brier_score_loss, roc_auc_score  # noqa: E402

from retinavasc.calibration import (IsotonicCalibrator, PlattCalibrator,  # noqa: E402
                                    expected_calibration_error, reliability_bins)
from retinavasc.config import load_config  # noqa: E402
from retinavasc.data.odir import patient_folds  # noqa: E402
from retinavasc.metrics import bootstrap_ci  # noqa: E402

METHODS = {"platt": PlattCalibrator, "isotonic": IsotonicCalibrator}
METRICS = {"brier": brier_score_loss, "ece": expected_calibration_error, "auroc": roc_auc_score}


def paired_brier_diff(y, p_a, p_b, groups, n=2000, seed=0):
    """Brier(a) - Brier(b) on the same images, patient-level paired bootstrap: (mean, low, high)."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(np.asarray(groups), return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    se = (p_a - y) ** 2 - (p_b - y) ** 2
    d = [se[np.concatenate([members[g] for g in rng.integers(0, len(uniq), len(uniq))])].mean() for _ in range(n)]
    return float(se.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def choose_on_val(val: pd.DataFrame, label: str, k: int = 5, seed: int = 0):
    """Out-of-fold calibrated probabilities on val for each method, patient-grouped folds."""
    folds = patient_folds(val["patient_id"], val[label], k, seed)
    y, p = val[label].to_numpy().astype(int), val["prob"].to_numpy()
    oof = {m: np.zeros(len(val)) for m in METHODS}
    for f in range(k):
        tr, te = folds != f, folds == f
        for m, cls in METHODS.items():
            oof[m][te] = cls().fit(p[tr], y[tr]).predict(p[te])
    d, lo, hi = paired_brier_diff(y, oof["isotonic"], oof["platt"], val["patient_id"].to_numpy())
    chosen = "isotonic" if hi < 0 else "platt"
    return chosen, {"oof_brier_platt": float(brier_score_loss(y, oof["platt"])),
                    "oof_brier_isotonic": float(brier_score_loss(y, oof["isotonic"])),
                    "isotonic_minus_platt": [d, lo, hi], "rule": "isotonic only if the 95% CI is below 0"}


def summarise(y, p, g) -> dict:
    out = {}
    for name, f in METRICS.items():
        out[name] = float(f(y, p))
        out[f"{name}_95ci"] = bootstrap_ci(y, p, metric=f, groups=g)
    out["mean_prob"] = float(np.mean(p))
    out["mean_prob_neg"], out["mean_prob_pos"] = float(p[y == 0].mean()), float(p[y == 1].mean())
    return out


def reliability_figure(y, before, after, after_name, path: Path):
    fig, (ax, axh) = plt.subplots(2, 1, figsize=(5.0, 6.2), dpi=150, height_ratios=[3, 1.2], sharex=True)
    ax.plot([0, 1], [0, 1], color="#d0d0d0", lw=1, zorder=0)
    for p, name, colour, style in [(before, "Before (raw model scores)", "#8a8a8a", "--"),
                                   (after, f"After ({after_name}, fitted on val)", "#257de0", "-")]:
        b = reliability_bins(y, p)
        ax.plot(b[:, 0], b[:, 1], color=colour, ls=style, lw=2, label=f"{name}: ECE {expected_calibration_error(y, p):.3f}")
        # Marker area grows with the number of images in the bin: sparse bins are noisy.
        ax.scatter(b[:, 0], b[:, 1], s=np.clip(8 + 2.5 * np.sqrt(b[:, 2]), 12, 70), color=colour, edgecolor="white",
                   linewidth=1, zorder=3)
        if p is after:
            for x, o, n in b:
                ax.annotate(f"n={int(n)}", (x, o), xytext=(6, -10), textcoords="offset points",
                            fontsize=7, color="#666666")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Observed share of positive images", fontsize=9, color="#191919")
    ax.set_title(f"Test split: {len(y)} images, {int(y.sum())} positive. 10 equal-width bins,\n"
                 "marker size = images in bin (n shown for 'after')",
                 fontsize=9, color="#191919", loc="left")
    ax.legend(loc="center right", fontsize=7.5, frameon=False, labelcolor="#191919")
    bins = np.linspace(0, 1, 21)
    axh.hist(before, bins=bins, color="#8a8a8a", alpha=0.55, label="before")
    axh.hist(after, bins=bins, color="#257de0", alpha=0.55, label="after")
    axh.set_yscale("log")
    axh.set_ylabel("Images (log)", fontsize=9, color="#191919")
    axh.set_xlabel("Predicted probability", fontsize=9, color="#191919")
    axh.legend(loc="upper right", fontsize=7.5, frameon=False, labelcolor="#191919")
    for a in (ax, axh):
        a.grid(color="#ececec", lw=0.8)
        a.tick_params(colors="#666666", labelsize=8)
        for s in a.spines.values():
            s.set_color("#cccccc")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--run", default="efficientnet_b0_image_H")
    ap.add_argument("--fig", default="docs/figures/calibration_test.png")
    args = ap.parse_args()
    cfg = load_config(args.config)
    label = cfg.data.label
    run_dir = Path(cfg.paths.output_dir) / args.run
    val_path = run_dir / "val_predictions.csv"
    if not val_path.exists():
        raise SystemExit(f"Missing {val_path}. Run: python scripts/evaluate.py "
                         f"--checkpoint {run_dir / 'best.pt'} --split val")
    cols = ["patient_id", label, "prob"]
    val, te = pd.read_csv(val_path, usecols=cols), pd.read_csv(run_dir / "test_predictions.csv", usecols=cols)
    yv, pv = val[label].to_numpy().astype(int), val["prob"].to_numpy()
    yt, pt, gt = te[label].to_numpy().astype(int), te["prob"].to_numpy(), te["patient_id"].to_numpy()

    chosen, choice = choose_on_val(val, label)
    fitted = {m: cls().fit(pv, yv) for m, cls in METHODS.items()}
    test_p = {"uncalibrated": pt, **{m: c.predict(pt) for m, c in fitted.items()}}
    res = {name: summarise(yt, p, gt) for name, p in test_p.items()}
    for m in METHODS:
        res[m]["brier_minus_uncalibrated"] = paired_brier_diff(yt, test_p[m], pt, gt)

    n_val_pos = int(val.groupby("patient_id")[label].max().sum())
    n_te_pos = int(te.groupby("patient_id")[label].max().sum())
    print(f"Calibrators fitted on val: {len(val)} images, {n_val_pos} positive patients")
    print(f"Choice on val (5-fold out-of-fold Brier): Platt {choice['oof_brier_platt']:.4f}, isotonic "
          f"{choice['oof_brier_isotonic']:.4f}, isotonic - Platt {choice['isotonic_minus_platt'][0]:+.4f} "
          f"[{choice['isotonic_minus_platt'][1]:+.4f}, {choice['isotonic_minus_platt'][2]:+.4f}] -> {chosen}")
    pl = fitted["platt"]
    print(f"Platt parameters: a = {pl.a:.3f}, b = {pl.b:.3f}")
    print(f"\nTEST split: {len(te)} images, {n_te_pos} positive patients (95% CIs: patient bootstrap)")
    print(f"{'':13s} {'Brier':>22s} {'ECE (10 bins)':>22s} {'AUROC':>22s} {'mean p H-':>9s} {'mean p H+':>9s}")
    for name, r in res.items():
        cell = lambda k: f"{r[k]:.4f} [{r[k + '_95ci'][0]:.4f}, {r[k + '_95ci'][1]:.4f}]"  # noqa: E731
        print(f"{name:13s} {cell('brier'):>22s} {cell('ece'):>22s} {cell('auroc'):>22s} "
              f"{r['mean_prob_neg']:9.3f} {r['mean_prob_pos']:9.3f}")
    for m in METHODS:
        d, lo, hi = res[m]["brier_minus_uncalibrated"]
        print(f"  Brier change, {m} - uncalibrated: {d:+.4f} [{lo:+.4f}, {hi:+.4f}]")

    saved = {**fitted[chosen].to_dict(), "chosen_on": "val only (see calibration.json)",
             "fitted_on": f"{val_path.name}: {len(val)} images, {n_val_pos} positive patients",
             "model_run": args.run}
    (run_dir / "calibrator.json").write_text(json.dumps(saved, indent=2))
    (run_dir / "calibration.json").write_text(json.dumps({"chosen": chosen, "choice_on_val": choice,
                                                           "test": res}, indent=2))
    fig = Path(args.fig)
    fig.parent.mkdir(parents=True, exist_ok=True)
    reliability_figure(yt, pt, test_p[chosen], "Platt" if chosen == "platt" else "isotonic", fig)
    print(f"\nSaved {run_dir / 'calibrator.json'} ({chosen}), {run_dir / 'calibration.json'}, {fig}")


if __name__ == "__main__":
    main()
