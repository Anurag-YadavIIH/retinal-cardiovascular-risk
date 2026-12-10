"""Stage ODIR images for AutoMorph (Phase 3b).

Copies the ORIGINAL full-resolution fundus photos (not the 512 px preprocessed
copies: AutoMorph works at 912 px and fine vessels would be lost) for the images
that passed our quality gate, into the layout AutoMorph expects:

    <out>/images/<filename>.jpg
    <out>/resolution_information.csv      columns: fundus,res

With --chunks K the images are split into <out>/chunk_1 ... chunk_K, each a
complete AutoMorph data folder (run.sh deletes Results/ when it starts, so every
chunk needs its own folder; useful for Kaggle's 12-hour sessions).

The resolution is a placeholder (0.008, AutoMorph's default) because ODIR has no
pixel size. That is fine for AVR (a ratio); CRAE/CRVE are divided by disc
diameter in biomarkers/automorph.py.

Examples
  pilot:  python scripts/prepare_automorph_input.py --out D:/automorph_pilot --pilot 50
  full:   python scripts/prepare_automorph_input.py --out D:/automorph_full
  case-control, 2 nights:  ... --out D:/automorph_cc --neg-per-pos 10 --chunks 2
  Kaggle: python scripts/prepare_automorph_input.py --out /kaggle/tmp/am --chunks 4 \\
              --originals "/kaggle/input/ocular-disease-recognition-odir5k/ODIR-5K/ODIR-5K/Training Images"
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from retinavasc.config import load_config


def select(df: pd.DataFrame, label: str, pilot: int | None, seed: int, neg_per_pos: int | None = None) -> pd.DataFrame:
    if neg_per_pos:
        # Case-control subsample: every positive patient plus neg_per_pos random negative
        # patients each (both eyes). AUROC does not depend on prevalence, so this answers
        # "do the features separate H+ from H-?" at a fraction of the cost.
        y_pat = df.groupby("patient_id")[label].max()
        pos = y_pat.index[y_pat == 1]
        neg = y_pat.index[y_pat == 0].to_series().sample(n=min(len(y_pat) - len(pos), neg_per_pos * len(pos)),
                                                         random_state=seed)
        return df[df["patient_id"].isin(set(pos) | set(neg))]
    if not pilot:
        return df
    # All positive test images first (so the pilot shows calibres for the cases we care about),
    # then fill up with a random mix of other images.
    pos_test = df[(df["split"] == "test") & (df[label] == 1)]
    rest = df.drop(pos_test.index)
    n_fill = max(pilot - len(pos_test), 0)
    fill = rest.sample(n=min(n_fill, len(rest)), random_state=seed)
    return pd.concat([pos_test.head(pilot), fill]).head(pilot)


def write_folder(rows: pd.DataFrame, originals: Path, folder: Path, res: float) -> int:
    img_dir = folder / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    copied, missing = 0, []
    for name in rows["filename"]:
        src = originals / name
        if not src.exists():
            missing.append(name)
            continue
        dst = img_dir / name
        if not dst.exists():
            shutil.copy2(src, dst)
        copied += 1
    names = sorted(p.name for p in img_dir.iterdir() if p.is_file())
    pd.DataFrame({"fundus": names, "res": res}).to_csv(folder / "resolution_information.csv", index=False)
    if missing:
        print(f"  [warn] {len(missing)} originals not found in {originals}, e.g. {missing[:3]}")
    return copied


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", required=True, help="AutoMorph data folder (AUTOMORPH_DATA). Avoid spaces in the path.")
    ap.add_argument("--originals", default=None,
                    help="folder with ODIR original images (default: <raw_dir>/ODIR-5K/ODIR-5K/Training Images)")
    ap.add_argument("--pilot", type=int, default=None, help="only N images (all H+ test images first)")
    ap.add_argument("--chunks", type=int, default=1, help="split into K chunk folders")
    ap.add_argument("--neg-per-pos", type=int, default=None,
                    help="case-control subsample: all H+ patients plus this many H- patients per H+ patient")
    ap.add_argument("--res", type=float, default=0.008, help="placeholder pixel resolution")
    args = ap.parse_args()
    cfg = load_config(args.config)
    label = cfg.data.label

    if " " in str(args.out):
        print("[warn] --out contains a space; AutoMorph's run.sh may not handle it.")
    originals = Path(args.originals) if args.originals else Path(cfg.paths.raw_dir) / "ODIR-5K" / "ODIR-5K" / "Training Images"
    if not originals.exists():
        raise SystemExit(f"Originals folder not found: {originals}. Pass --originals.")

    meta = pd.read_csv(Path(cfg.paths.processed_dir) / "metadata.csv")  # quality-gated images only
    rows = select(meta, label, args.pilot, cfg.seed, args.neg_per_pos).reset_index(drop=True)
    print(f"Selected {len(rows)} images from {rows['patient_id'].nunique()} patients "
          f"({int(rows.groupby('patient_id')[label].max().sum())} H+ patients)")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows[["filename", "patient_id", "split", label]].to_csv(out / "manifest.csv", index=False)

    if args.chunks <= 1:
        n = write_folder(rows, originals, out, args.res)
        print(f"Staged {n} images in {out} ({int(rows[label].sum())} H+ images). Run AutoMorph with AUTOMORPH_DATA={out}")
    else:
        # keep both eyes of a patient in the same chunk
        pids = rows["patient_id"].drop_duplicates().to_numpy()
        chunk_of = {p: i % args.chunks for i, p in enumerate(pids)}
        for k in range(args.chunks):
            part = rows[rows["patient_id"].map(chunk_of) == k]
            n = write_folder(part, originals, out / f"chunk_{k + 1}", args.res)
            print(f"chunk_{k + 1}: {n} images")
        print(f"Staged {len(rows)} images in {args.chunks} chunks under {out}. Run AutoMorph once per chunk folder.")


if __name__ == "__main__":
    main()
