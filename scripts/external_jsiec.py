"""External test on JSIEC 1000 (Joint Shantou International Eye Centre, Zenodo 3477553).

An open dataset from another hospital and population (China), free to use for any
purpose. The ODIR-trained image model is applied WITHOUT retraining:
  positives: class folder "11.Severe hypertensive retinopathy" (15 images)
  negatives: every other class folder (normal eyes and 37 other conditions)

Reported:
  * AUROC, positives vs all other images, with a 95% bootstrap CI (no patient IDs in
    JSIEC, so images are resampled; with 15 positives the interval is wide)
  * AUROC excluding the blurred-fundus classes (easy negatives that score near 0)
  * AUROC vs normal eyes only, and vs look-alike conditions (DR1-3, BRVO, CRVO, massive
    hard exudates, cotton-wool spots, vessel tortuosity, preretinal haemorrhage)
  * mean predicted score per class, so it is visible what else the model flags
Caveat: JSIEC's positives are SEVERE hypertensive retinopathy, more advanced than most
ODIR H cases, so this is an easier test than ODIR's.

Usage:
  python scripts/external_jsiec.py --checkpoint outputs/efficientnet_b0_image_H/best.pt \\
      --root "D:/GItHub projects/retinavasc_data/jsiec/1000images"
Output: outputs/<run>/external_jsiec/{predictions.csv, results.json}
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from retinavasc.config import get_device, load_config
from retinavasc.data.dataset import FundusDataset
from retinavasc.engine import predict
from retinavasc.metrics import bootstrap_ci
from retinavasc.models.classifier import ImageClassifier

EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
POSITIVE = "11.Severe hypertensive retinopathy"
NORMAL = "0.0.Normal"
# Conditions whose signs overlap with hypertensive retinopathy (haemorrhages, exudates, vessel changes).
# Explicit class names: an earlier substring match on "DR" also caught "Dragged Disc" and the
# blurred-fundus classes ("... PDR"), which score near 0 and made this comparison look easier.
LOOKALIKES = ["0.3.DR1", "1.0.DR2", "1.1.DR3", "2.0.BRVO", "2.1.CRVO", "20.Massive hard exudates",
              "22.Cotton-wool spots", "23.Vessel tortuosity", "25.Preretinal hemorrhage"]
BLUR_PREFIX = "29."  # "29.0.Blur fundus without PDR", "29.1.Blur fundus with suspected PDR"


def collect(root: Path) -> pd.DataFrame:
    rows = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        for f in sorted(d.iterdir()):
            if f.suffix.lower() in EXTS:
                rows.append({"image_path": str(f), "class": d.name, "H": int(d.name == POSITIVE)})
    df = pd.DataFrame(rows)
    if df.empty or df["H"].sum() == 0:
        raise SystemExit(f"No images, or no '{POSITIVE}' folder, under {root}")
    return df


def auroc_ci(y, p):
    return {"auroc": float(roc_auc_score(y, p)), "auroc_95ci": bootstrap_ci(y, p),
            "n": int(len(y)), "n_pos": int(np.sum(y))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--root", default="D:/GItHub projects/retinavasc_data/jsiec/1000images")
    args = ap.parse_args()
    cfg = load_config(args.config)
    device = get_device(cfg.train.device)

    df = collect(Path(args.root))
    print(f"JSIEC: {len(df)} images in {df['class'].nunique()} classes, {int(df['H'].sum())} positive")

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if ckpt.get("fusion"):
        raise SystemExit("Use the image-only checkpoint (JSIEC has no biomarkers or age/sex).")
    model = ImageClassifier(cfg.model.backbone, False, cfg.model.dropout)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    nw = cfg.train.num_workers
    dl = DataLoader(FundusDataset(df, "H", cfg.data.image_size), batch_size=16, shuffle=False,
                    num_workers=nw, persistent_workers=nw > 0)
    y, p = predict(model, dl, device)
    df["prob"] = p

    res = {"all_vs_severe_hr": auroc_ci(y, p)}
    nb = df[~df["class"].str.startswith(BLUR_PREFIX)]
    res["all_excluding_blur"] = auroc_ci(nb["H"].to_numpy(), nb["prob"].to_numpy())
    normal = df[(df["class"] == NORMAL) | (df["H"] == 1)]
    res["vs_normal_only"] = auroc_ci(normal["H"].to_numpy(), normal["prob"].to_numpy())
    missing = sorted(set(LOOKALIKES) - set(df["class"]))
    if missing:
        print(f"[warn] look-alike classes not found: {missing}")
    look = df["class"].isin(LOOKALIKES) & (df["H"] == 0)
    sub = df[look | (df["H"] == 1)]
    res["vs_lookalikes"] = auroc_ci(sub["H"].to_numpy(), sub["prob"].to_numpy())
    res["lookalike_classes"] = sorted(df.loc[look, "class"].unique().tolist())
    per_class = (df.groupby("class")["prob"].agg(["count", "mean", "median"])
                 .sort_values("mean", ascending=False).round(3))
    res["per_class"] = per_class.reset_index().to_dict(orient="records")

    run_dir = Path(args.checkpoint).parent / "external_jsiec"
    run_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(run_dir / "predictions.csv", index=False)
    (run_dir / "results.json").write_text(json.dumps(res, indent=2, default=float))

    print("\nExternal test on JSIEC (model trained on ODIR, not retrained)")
    for k in ["all_vs_severe_hr", "all_excluding_blur", "vs_normal_only", "vs_lookalikes"]:
        r = res[k]
        print(f"  {k:18s} AUROC {r['auroc']:.3f} [{r['auroc_95ci'][0]:.3f}, {r['auroc_95ci'][1]:.3f}]"
              f"  ({r['n_pos']} positive of {r['n']})")
    print("\nMean predicted score per class (top 12):")
    print(per_class.head(12).to_string())
    print(f"\nSaved {run_dir}")


if __name__ == "__main__":
    main()
