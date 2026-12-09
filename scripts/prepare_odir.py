"""Step 1: load ODIR-5K labels, run the quality gate, make patient-grouped splits.

Output: data/processed/metadata.csv  (one row per image, with `split` and quality columns)
"""
import argparse
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from retinavasc.config import load_config, seed_everything
from retinavasc.data.dataset import read_rgb
from retinavasc.data.odir import describe, load_odir, split_by_patient
from retinavasc.preprocessing.quality import assess_quality


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg.seed)

    df = load_odir(cfg.paths.csv, cfg.paths.image_dir)
    if df.empty:
        raise SystemExit(f"No images found. Check paths.csv / paths.image_dir in {args.config}")

    if cfg.quality.enabled:
        qparams = {k: v for k, v in cfg.quality.items() if k != "enabled"}
        reports = [assess_quality(read_rgb(p), **qparams).to_dict() for p in tqdm(df["image_path"], desc="quality")]
        q = pd.DataFrame(reports).add_prefix("q_")
        df = pd.concat([df, q], axis=1)
        print(f"Quality gate: {(~df['q_passed']).sum()} of {len(df)} images rejected")
        print(df.loc[~df["q_passed"], "q_reason"].value_counts().head())
        rejected = Path(cfg.paths.processed_dir) / "quality_rejected.csv"
        rejected.parent.mkdir(parents=True, exist_ok=True)
        df.loc[~df["q_passed"]].to_csv(rejected, index=False)
        print(f"Rejected images listed in {rejected} (open a few to check the thresholds)")
        df = df[df["q_passed"]].reset_index(drop=True)

    df = split_by_patient(df, cfg.data.val_frac, cfg.data.test_frac, cfg.seed, label=cfg.data.label)
    print(describe(df, cfg.data.label))
    out = Path(cfg.paths.processed_dir) / "metadata.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
