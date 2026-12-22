"""Summarise image and fusion runs trained with different seeds.

Reads outputs/efficientnet_b0_{image,fusion}_H[_seed<k>]/test_predictions.csv (written by
evaluate.py) and reports, on the same 905 test images:
  * test AUROC per run (patient-bootstrap CI), patient-level AUROC and best epoch
  * mean and range across seeds for each model
  * the paired fusion minus image difference for each seed
  * a seed ensemble per model (mean of the runs' probabilities)
  * the paired gain of every run and ensemble over the age and sex baseline
    (outputs/tabular/holdout_predictions.csv, written by train_tabular.py)
The config seed (42) is the original run; extra seeds come from train.py --seed k.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from retinavasc.config import load_config
from retinavasc.metrics import evaluate_predictions, paired_auroc_diff

KEY = ["image_path"]


def find_runs(out_dir: Path, kind: str, label: str, base_seed: int) -> dict[int, Path]:
    runs = {}
    base = out_dir / f"efficientnet_b0_{kind}_{label}"
    if (base / "test_predictions.csv").exists():
        runs[base_seed] = base
    for d in sorted(out_dir.glob(f"efficientnet_b0_{kind}_{label}_seed*")):
        if (d / "test_predictions.csv").exists():
            runs[int(d.name.rsplit("_seed", 1)[1])] = d
    return runs


def load_probs(run_dir: Path, label: str) -> pd.DataFrame:
    df = pd.read_csv(run_dir / "test_predictions.csv")
    return df[KEY + ["patient_id", label, "prob"]].sort_values(KEY).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    label, out_dir = cfg.data.label, Path(cfg.paths.output_dir)

    runs = {k: find_runs(out_dir, k, label, cfg.seed) for k in ["image", "fusion"]}
    probs = {k: {s: load_probs(d, label) for s, d in r.items()} for k, r in runs.items()}
    ref = next(iter(probs["image"].values()))
    for kind in probs:
        for s, df in probs[kind].items():
            if not df[KEY].equals(ref[KEY]):
                raise SystemExit(f"{kind} seed {s}: test images differ from the reference run")
    y, pid = ref[label].to_numpy(), ref["patient_id"].to_numpy()

    out = {"per_run": [], "per_model": {}, "paired_fusion_minus_image": [], "ensemble": {}}
    print(f"Test split: {len(y)} images, {int(y.sum())} positive images\n")
    print(f"{'model':8s} {'seed':>4s}  {'AUROC':>6s}  {'95% CI':>16s}  {'patient':>7s}  best epoch")
    for kind in ["image", "fusion"]:
        aucs = []
        for s, d in sorted(runs[kind].items()):
            res = evaluate_predictions(pid, y, probs[kind][s]["prob"].to_numpy())
            ep = json.loads((d / "test_metrics.json").read_text()).get("best_epoch")
            lo, hi = res["auroc_95ci"]
            print(f"{kind:8s} {s:4d}  {res['auroc']:.3f}  [{lo:.3f}, {hi:.3f}]  {res['patient_auroc']:.3f}    {ep}")
            out["per_run"].append({"model": kind, "seed": s, "auroc": res["auroc"], "auroc_95ci": res["auroc_95ci"],
                                   "patient_auroc": res["patient_auroc"], "best_epoch": ep})
            aucs.append(res["auroc"])
        if aucs:
            out["per_model"][kind] = {"n_seeds": len(aucs), "mean_auroc": float(np.mean(aucs)),
                                      "min_auroc": float(np.min(aucs)), "max_auroc": float(np.max(aucs))}

    print("\nAcross seeds:")
    for kind, v in out["per_model"].items():
        print(f"  {kind:7s} mean AUROC {v['mean_auroc']:.3f}, range {v['min_auroc']:.3f} to {v['max_auroc']:.3f} "
              f"({v['n_seeds']} seeds)")

    print("\nPaired fusion minus image, same seed (patient bootstrap):")
    for s in sorted(set(probs["image"]) & set(probs["fusion"])):
        d, lo, hi, share = paired_auroc_diff(y, probs["fusion"][s]["prob"], probs["image"][s]["prob"], pid)
        print(f"  seed {s:3d}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  share <= 0: {share:.2f}")
        out["paired_fusion_minus_image"].append({"seed": s, "diff": d, "ci": [lo, hi], "share_le_0": share})

    ens = {k: np.mean([p["prob"].to_numpy() for p in v.values()], axis=0) for k, v in probs.items() if v}
    print("\nSeed ensembles (mean probability over seeds):")
    for kind, p in ens.items():
        res = evaluate_predictions(pid, y, p)
        lo, hi = res["auroc_95ci"]
        print(f"  {kind:7s} AUROC {res['auroc']:.3f} [{lo:.3f}, {hi:.3f}]  patient {res['patient_auroc']:.3f}")
        out["ensemble"][kind] = {"auroc": res["auroc"], "auroc_95ci": res["auroc_95ci"],
                                 "patient_auroc": res["patient_auroc"]}
    if len(ens) == 2:
        d, lo, hi, share = paired_auroc_diff(y, ens["fusion"], ens["image"], pid)
        print(f"  fusion minus image ensemble: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  share <= 0: {share:.2f}")
        out["ensemble"]["fusion_minus_image"] = {"diff": d, "ci": [lo, hi], "share_le_0": share}

    base_csv = out_dir / "tabular" / "holdout_predictions.csv"
    if base_csv.exists():
        base = pd.read_csv(base_csv).sort_values(KEY).reset_index(drop=True)
        if not base[KEY].equals(ref[KEY]):
            raise SystemExit("holdout_predictions.csv covers different test images")
        out["gain_over_age_sex"] = []
        print("\nPaired gain over age and sex:")
        rows = [(k, str(s), df["prob"]) for k in probs for s, df in sorted(probs[k].items())]
        rows += [(k, "ensemble", p) for k, p in ens.items()]
        for kind, name, p in rows:
            d, lo, hi, share = paired_auroc_diff(y, p, base["p_age_sex_only"], pid)
            print(f"  {kind:7s} {name:>8s}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            out["gain_over_age_sex"].append({"model": kind, "run": name, "diff": d, "ci": [lo, hi], "share_le_0": share})
    else:
        print(f"\n[warn] {base_csv} not found: run train_tabular.py for the gain over age and sex")

    (out_dir / "seeds_summary.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_dir / 'seeds_summary.json'}")


if __name__ == "__main__":
    main()
