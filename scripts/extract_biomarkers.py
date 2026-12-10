"""Step 2: compute baseline vessel biomarkers for every image.

Output: data/processed/metadata_biomarkers.csv
Optionally merges AutoMorph features:  --automorph file1.csv [file2.csv ...]
  (several files, e.g. one zone-B CSV per Kaggle chunk, are combined first).
  --automorph-only: skip the ~14 min classical extraction and add AutoMorph features
  to the existing metadata_biomarkers.csv (any old am_ columns are replaced).
"""
import argparse
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from retinavasc.biomarkers.automorph import load_automorph_features, merge_with_metadata
from retinavasc.biomarkers.vessels import BIOMARKERS, vessel_biomarkers
from retinavasc.config import load_config
from retinavasc.data.dataset import read_rgb
from retinavasc.preprocessing.fundus import crop_to_fundus


def load_all(paths) -> pd.DataFrame:
    """Load one or more AutoMorph CSVs (e.g. one per chunk) into one table."""
    parts = [load_automorph_features(p) for p in paths]
    am = pd.concat(parts, ignore_index=True).drop_duplicates("image_stem")
    print(f"AutoMorph files: {len(paths)}, rows: {len(am)}")
    return am


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--automorph", nargs="+", default=None, help="AutoMorph feature CSV(s) to merge")
    ap.add_argument("--automorph-only", action="store_true",
                    help="only (re)merge AutoMorph into the existing metadata_biomarkers.csv")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = Path(cfg.paths.processed_dir) / "metadata_biomarkers.csv"

    if args.automorph_only:
        if not args.automorph:
            raise SystemExit("--automorph-only needs --automorph <csv> [<csv> ...]")
        df = pd.read_csv(out)
        df = df.drop(columns=[c for c in df.columns if c.startswith("am_")])
        df = merge_with_metadata(df, load_all(args.automorph))
        df.to_csv(out, index=False)
        print(f"Saved {out} with {sum(c.startswith('am_') for c in df.columns)} AutoMorph columns")
        return

    meta_path = Path(cfg.paths.processed_dir) / "metadata.csv"
    df = pd.read_csv(meta_path)
    feats, errors = [], []
    for p in tqdm(df["image_path"], desc="biomarkers"):
        try:
            feats.append(vessel_biomarkers(crop_to_fundus(read_rgb(p))))
        except Exception as e:  # one bad image must not kill the whole run
            errors.append((p, repr(e)))
            feats.append({k: float("nan") for k in ["vessel_contrast", *BIOMARKERS]})
    df = pd.concat([df, pd.DataFrame(feats)], axis=1)
    if errors:
        err_path = Path(cfg.paths.processed_dir) / "biomarker_errors.csv"
        pd.DataFrame(errors, columns=["image_path", "error"]).to_csv(err_path, index=False)
        print(f"{len(errors)} images failed; see {err_path}")
    n_nan = df["vessel_density"].isna().sum() - len(errors)
    print(f"{n_nan} of {len(df)} images had too little vessel contrast; their biomarkers are NaN "
          f"(imputed later). vessel_contrast percentiles 1/5/50: "
          f"{df['vessel_contrast'].quantile([.01, .05, .5]).round(1).tolist()}")

    if args.automorph:
        df = merge_with_metadata(df, load_all(args.automorph))
        print("Merged AutoMorph columns:", [c for c in df.columns if c.startswith("am_")])

    df.to_csv(out, index=False)
    print(df.groupby(cfg.data.label)[BIOMARKERS].agg(["mean", "std"]).round(4).T)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
