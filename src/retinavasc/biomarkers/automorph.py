"""Merge AutoMorph outputs into the project's metadata table.

AutoMorph (https://github.com/rmaphoh/AutoMorph) runs quality grading, vessel
segmentation, artery/vein classification and optic-disc detection, then writes
Results/M3/Macular_Features.csv and Disc_Features.csv (one row per image, keyed by
`Name`). Use Macular_Features.csv for ODIR, whose photos are mostly macula-centred.

Things this loader handles:
  * AutoMorph saves images as .png, so `Name` is e.g. "0_left.png" while ODIR's
    filename is "0_left.jpg". Rows are joined on the name WITHOUT extension; a join
    on the full filename would silently leave every AutoMorph column empty.
  * AutoMorph writes missing values as blanks; they become NaN.
  * ODIR mixes cameras and has no pixel size, so absolute CRAE/CRVE are not
    comparable across images. AVR is a ratio and is fine. For CRAE/CRVE we add
    versions divided by the optic disc diameter (mean of Disc_height, Disc_width),
    the usual way to normalise calibre without a known pixel size.

Check what your run produced with `list_columns()` and adjust KEYWORDS if needed.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

KEYWORDS = ["CRAE", "CRVE", "AVR", "Fractal", "Tortuosity", "Density", "Width"]
DISC_COLS = ["Disc_height", "Disc_width"]
# The paper's key calibre features, in a disc-normalised, camera-comparable form.
CORE_FEATURES = ["am_AVR_Knudtson_zone_b", "am_CRAE_Knudtson_zone_b_per_disc", "am_CRVE_Knudtson_zone_b_per_disc"]


def list_columns(csv_path: str | Path) -> list[str]:
    return list(pd.read_csv(csv_path, nrows=1).columns)


def _stem(s) -> str:
    return Path(str(s)).stem


def load_automorph_features(csv_path: str | Path, keywords: list[str] = KEYWORDS) -> pd.DataFrame:
    """Return one row per image: `image_stem` plus `am_*` feature columns."""
    df = pd.read_csv(csv_path)
    name_col = next((c for c in df.columns if c.lower() in {"name", "image", "filename", "image_id"}), df.columns[0])
    keep = [c for c in df.columns
            if c != name_col and not c.startswith(("Disc_", "Cup_", "CDR"))  # disc/cup size are not vessel features
            and any(k.lower() in c.lower() for k in keywords)]
    disc = [c for c in DISC_COLS if c in df.columns]
    feats = df[keep + disc].apply(pd.to_numeric, errors="coerce")

    out = pd.DataFrame({"image_stem": df[name_col].map(_stem)})
    for c in keep:
        out[f"am_{c}"] = feats[c]
    if len(disc) == 2:
        dd = feats[disc].mean(axis=1).where(lambda s: s > 0)
        out["am_disc_diameter"] = dd
        for c in keep:
            if c.startswith(("CRAE", "CRVE")):
                out[f"am_{c}_per_disc"] = feats[c] / dd
    out = out.drop_duplicates("image_stem")
    return out


def merge_with_metadata(meta: pd.DataFrame, automorph: pd.DataFrame) -> pd.DataFrame:
    """Left-join AutoMorph features onto the metadata by filename stem, and say how many matched."""
    meta = meta.copy()
    meta["image_stem"] = meta["filename"].map(_stem)
    merged = meta.merge(automorph, on="image_stem", how="left").drop(columns="image_stem")
    am_cols = [c for c in automorph.columns if c.startswith("am_")]
    matched = int(merged[am_cols].notna().any(axis=1).sum()) if am_cols else 0
    print(f"AutoMorph: features for {matched} of {len(merged)} images "
          f"({len(automorph)} rows in the AutoMorph file; images it graded as rejectable have none)")
    if matched == 0:
        raise ValueError("No AutoMorph rows matched any image. Check that the CSV's Name column holds "
                         "ODIR file names (e.g. 0_left.png) and that you passed Macular_Features.csv.")
    if matched < 0.5 * len(merged):
        warnings.warn(f"Only {matched}/{len(merged)} images got AutoMorph features.")
    core = [c for c in CORE_FEATURES if c in merged.columns]
    if core:
        print("  core features present:", ", ".join(core))
    return merged


def missing_by_label(df: pd.DataFrame, label: str, col: str = "am_AVR_Knudtson_zone_b") -> pd.Series:
    """Share of images without the feature, per label value. If it differs a lot between
    classes, 'missing' itself carries label information (as happened with the classical
    biomarkers), so impute before any model that can branch on NaN."""
    if col not in df.columns:
        return pd.Series(dtype=float)
    return df[col].isna().groupby(df[label]).mean()
