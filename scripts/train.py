"""Step 4/5: fine-tune an image model (or image+biomarker fusion with --fusion).

Saves the best checkpoint by validation AUROC to outputs/<run_name>/best.pt
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from retinavasc.config import get_device, load_config, seed_everything
from retinavasc.data.dataset import FundusDataset
from retinavasc.engine import predict, train_one_epoch
from retinavasc.metrics import evaluate_predictions
from retinavasc.models.classifier import FusionClassifier, ImageClassifier


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--fusion", action="store_true", help="use image + tabular biomarkers")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--seed", type=int, default=None,
                    help="override the config seed; the run name gets a _seed<k> suffix")
    ap.add_argument("--epochs", type=int, default=None, help="override train.epochs")
    args = ap.parse_args()
    cfg = load_config(args.config)
    # Config attribute access returns copies of nested dicts, so set through the keys.
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    seed_everything(cfg.seed)
    device = get_device(cfg.train.device)
    label = cfg.data.label

    meta = "metadata_biomarkers.csv" if args.fusion else "metadata.csv"
    df = pd.read_csv(Path(cfg.paths.processed_dir) / meta)
    tab_cols = [c for c in cfg.fusion.tabular_features if c in df.columns] if args.fusion else None
    tr, va = df[df.split == "train"], df[df.split == "val"]

    ds_tr = FundusDataset(tr, label, cfg.data.image_size, train=True, tabular_cols=tab_cols)
    stats = (ds_tr.tab_mean, ds_tr.tab_std) if tab_cols else None
    ds_va = FundusDataset(va, label, cfg.data.image_size, tabular_cols=tab_cols, tabular_stats=stats)
    nw = cfg.train.num_workers
    # persistent_workers: on Windows each worker is a fresh process that re-imports
    # torch, so restarting them every epoch costs ~10-30 s.
    kw = dict(batch_size=cfg.train.batch_size, num_workers=nw, pin_memory=device.type == "cuda",
              persistent_workers=nw > 0)
    dl_tr = DataLoader(ds_tr, shuffle=True, drop_last=len(ds_tr) > cfg.train.batch_size, **kw)
    dl_va = DataLoader(ds_va, shuffle=False, **kw)

    m = cfg.model
    if args.fusion:
        model = FusionClassifier(m.backbone, len(tab_cols), cfg.fusion.hidden_dim, m.pretrained, m.dropout, m.retfound_weights)
    else:
        model = ImageClassifier(m.backbone, m.pretrained, m.dropout, m.retfound_weights)
    if m.freeze_backbone:
        for p in model.backbone.parameters():
            p.requires_grad = False
    model.to(device)

    n_pos = tr[label].sum()
    pw = (len(tr) - n_pos) / max(n_pos, 1) if cfg.train.pos_weight == "auto" else float(cfg.train.pos_weight)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, dtype=torch.float32, device=device))
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.train.epochs)

    run = args.run_name or f"{m.backbone.split('.')[0]}_{'fusion' if args.fusion else 'image'}_{label}"
    if args.seed is not None and not args.run_name:
        run += f"_seed{args.seed}"
    out_dir = Path(cfg.paths.output_dir) / run
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"device {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "")
          + f" | train {len(tr)} images, {int(n_pos)} positive | val {len(va)} images | pos_weight {pw:.1f}")
    va_pids = va["patient_id"].to_numpy()
    best, history = -1.0, []
    for epoch in range(cfg.train.epochs):
        t0 = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        loss = train_one_epoch(model, dl_tr, optimizer, criterion, device)
        y, p = predict(model, dl_va, device)
        met = evaluate_predictions(va_pids, y, p, ci=False)
        scheduler.step()
        mem = f" | GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB" if device.type == "cuda" else ""
        history.append({"epoch": epoch + 1, "train_loss": loss, "seconds": round(time.time() - t0, 1), **met})
        print(f"epoch {epoch + 1:2d} loss {loss:.4f} val_auroc {met['auroc']:.3f} "
              f"val_patient_auroc {met.get('patient_auroc', float('nan')):.3f} val_auprc {met['auprc']:.3f} "
              f"| {time.time() - t0:.0f}s{mem}")
        # Select on patient-level AUROC: H is a per-patient label, and val has only
        # ~15 positive patients, so this is the less noisy of the two.
        sel = met.get("patient_auroc", met["auroc"])
        score = sel if sel == sel else -loss  # nan-safe
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))  # every epoch, survives a crash
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "config": dict(cfg), "fusion": args.fusion,
                        "tabular_cols": tab_cols,
                        "tabular_stats": [s.to_dict() for s in stats] if stats else None,
                        "epoch": epoch + 1}, out_dir / "best.pt")
    print(f"Best val patient AUROC {best:.3f}. Checkpoint: {out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
