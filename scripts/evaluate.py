"""Step 6: evaluate a checkpoint on the held-out test split (with bootstrap CI).

--split val scores the validation split instead (writes val_predictions.csv). compare.py
uses it to pick the AND-rule threshold on val, never on test."""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from retinavasc.config import get_device, load_config
from retinavasc.data.dataset import FundusDataset
from retinavasc.engine import predict
from retinavasc.metrics import evaluate_predictions
from retinavasc.models.classifier import FusionClassifier, ImageClassifier


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", default="test", choices=["test", "val"])
    args = ap.parse_args()
    cfg = load_config(args.config)
    device = get_device(cfg.train.device)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    label, m = cfg.data.label, cfg.model

    fusion = ckpt.get("fusion", False)
    df = pd.read_csv(Path(cfg.paths.processed_dir) / ("metadata_biomarkers.csv" if fusion else "metadata.csv"))
    te = df[df.split == args.split]
    tab_cols = ckpt.get("tabular_cols")
    stats = tuple(pd.Series(s) for s in ckpt["tabular_stats"]) if ckpt.get("tabular_stats") else None
    ds = FundusDataset(te, label, cfg.data.image_size, tabular_cols=tab_cols, tabular_stats=stats)
    dl = DataLoader(ds, batch_size=cfg.train.batch_size, num_workers=cfg.train.num_workers)

    if fusion:
        model = FusionClassifier(m.backbone, len(tab_cols), cfg.fusion.hidden_dim, False, m.dropout)
    else:
        model = ImageClassifier(m.backbone, False, m.dropout)
    model.load_state_dict(ckpt["model"])
    model.to(device)

    y, p = predict(model, dl, device)
    res = evaluate_predictions(te["patient_id"].to_numpy(), y, p)  # same metrics as train_tabular.py
    res["best_epoch"] = ckpt.get("epoch")
    print(json.dumps(res, indent=2))
    out = Path(args.checkpoint).parent
    (out / f"{args.split}_metrics.json").write_text(json.dumps(res, indent=2))
    te.assign(prob=p).to_csv(out / f"{args.split}_predictions.csv", index=False)
    print(f"Saved {out / f'{args.split}_metrics.json'} and {args.split}_predictions.csv")


if __name__ == "__main__":
    main()
