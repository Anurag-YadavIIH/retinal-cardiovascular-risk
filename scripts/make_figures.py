"""Figures for the README, made from saved predictions (no model is run).

  docs/figures/roc_test.png          ROC curves on the test split: image model, fusion,
                                     gboost and the age and sex baseline, same images
  docs/figures/gradcam_examples.png  copied from outputs/<image run>/explain/
  docs/figures/mean_cam.png          copied from outputs/<image run>/explain/

Run after train_tabular.py, evaluate.py (image and fusion runs) and explain.py.
"""
import argparse
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

from retinavasc.config import load_config  # noqa: E402

# (column, legend name, colour, line style). Colours: categorical slots 1 to 3 of the
# validated reference palette; the baseline is a neutral grey reference line.
CURVES = [
    ("p_efficientnet_b0_image_H", "Image model (EfficientNet-B0)", "#257de0", "-"),
    ("p_efficientnet_b0_fusion_H", "Fusion (image + age, sex, vessels)", "#f47230", "--"),
    ("p_gboost", "Vessel measurements + age, sex (gboost)", "#00b894", "-."),
    ("p_age_sex_only", "Age and sex only", "#8a8a8a", ":"),
]


def roc_figure(df: pd.DataFrame, label: str, path: Path):
    y = df[label].astype(int)
    fig, ax = plt.subplots(figsize=(5.0, 5.0), dpi=150)
    ax.plot([0, 1], [0, 1], color="#d0d0d0", lw=1, zorder=0)
    for col, name, colour, style in CURVES:
        fpr, tpr, _ = roc_curve(y, df[col])
        ax.plot(fpr, tpr, color=colour, ls=style, lw=2, label=f"{name}: AUROC {roc_auc_score(y, df[col]):.3f}")
    n_pos_pat = int(df.groupby("patient_id")[label].max().sum())
    ax.set_title(f"Test split: {len(df)} images, {int(y.sum())} positive ({n_pos_pat} patients)",
                 fontsize=9, color="#191919", loc="left")
    ax.set_xlabel("False positive rate (1 - specificity)", fontsize=9, color="#191919")
    ax.set_ylabel("True positive rate (sensitivity)", fontsize=9, color="#191919")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_aspect("equal")
    ax.grid(color="#ececec", lw=0.8)
    ax.tick_params(colors="#666666", labelsize=8)
    for s in ax.spines.values():
        s.set_color("#cccccc")
    # Legend below the plot: inside, it would cover the lower curves.
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.13), fontsize=7.5, frameon=False,
              labelcolor="#191919", handlelength=2.8)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--image-run", default="efficientnet_b0_image_H")
    ap.add_argument("--out", default="docs/figures")
    args = ap.parse_args()
    cfg = load_config(args.config)
    label, out = cfg.data.label, Path(cfg.paths.output_dir)
    fig_dir = Path(args.out)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(out / "tabular" / "holdout_predictions.csv")
    for run in ["efficientnet_b0_image_H", "efficientnet_b0_fusion_H"]:
        p = pd.read_csv(out / run / "test_predictions.csv", usecols=["image_path", "prob"])
        df = df.merge(p.rename(columns={"prob": f"p_{run}"}), on="image_path", how="inner")
    df = df.dropna(subset=[c for c, *_ in CURVES])
    roc_figure(df, label, fig_dir / "roc_test.png")
    print(f"Saved {fig_dir / 'roc_test.png'} ({len(df)} test images)")

    for name in ["gradcam_examples.png", "mean_cam.png"]:
        src = out / args.image_run / "explain" / name
        if src.exists():
            shutil.copy(src, fig_dir / name)
            print(f"Copied {src} -> {fig_dir / name}")
        else:
            print(f"[missing] {src}: run scripts/explain.py first")


if __name__ == "__main__":
    main()
