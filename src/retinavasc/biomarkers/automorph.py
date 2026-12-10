"""Merge AutoMorph outputs into the project's metadata table.

AutoMorph (https://github.com/rmaphoh/AutoMorph) runs quality grading, vessel
segmentation, artery/vein classification and optic-disc detection, then measures
vessel features. Two kinds of file can be loaded:
  * Results/M3/Macular_Features.csv (after AutoMorph's csv_merge.py): all zones,
    columns suffixed _zone_b / _zone_c, missing values blank.
  * Results/M3/Macular_centred/Macular_Zone_B_Measurement.csv (the raw zone-B file,
    when only that zone script is run to save time): no suffix, missing values -1.
    The suffix is added here from the file name, so both give the same columns.
Use the macula-centred files for ODIR, whose photos are mostly macula-centred.

Cleaning (AutoMorph quirks found in the pilot):
  * -1 is AutoMorph's "could not measure"; it becomes NaN everywhere.
  * When one of CRAE/CRVE could not be measured, AutoMorph still computes AVR from
    the -1, giving values like -99.02 or -0.004. AVR is set to NaN unless both
    CRAE and CRVE are valid and 0 < AVR <= 1.5 (normal AVR is about 0.6 to 0.8).
  * AutoMorph writes .png names ("0_left.png") while ODIR files are .jpg, so rows
    are joined on the name WITHOUT extension.
  * ODIR mixes cameras and has no pixel size, so absolute CRAE/CRVE are not
    comparable across images. AVR is a ratio and is fine. For CRAE/CRVE we add
    versions divided by the optic disc diameter (mean of Disc_height, Disc_width).
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

KEYWORDS = ["CRAE", "CRVE", "AVR", "Fractal", "Tortuosity", "Density", "Width"]
DISC_COLS = ["Disc_height", "Disc_width"]
AVR_MAX = 1.5
# The paper's key calibre features, in a disc-normalised, camera-comparable form.
CORE_FEATURES = ["am_AVR_Knudtson_zone_b", "am_CRAE_Knudtson_zone_b_per_disc", "am_CRVE_Knudtson_zone_b_per_disc"]


def list_columns(csv_path: str | Path) -> list[str]:
    return list(pd.read_csv(csv_path, nrows=1).columns)


def _stem(s) -> str:
    return Path(str(s)).stem


def _zone_suffix(csv_path: str | Path) -> str:
    m = re.search(r"zone_([bc])", Path(csv_path).name, re.IGNORECASE)
    return f"_zone_{m.group(1).lower()}" if m else ""


def clean_avr(feats: pd.DataFrame) -> pd.DataFrame:
    """NaN-out AVR values that AutoMorph computed from a missing CRAE or CRVE."""
    feats = feats.copy()
    for c in [c for c in feats.columns if c.startswith("AVR_")]:
        rest = c[len("AVR_"):]
        crae, crve = feats.get(f"CRAE_{rest}"), feats.get(f"CRVE_{rest}")
        bad = ~feats[c].between(0, AVR_MAX, inclusive="right")
        if crae is not None and crve is not None:
            bad |= crae.isna() | crve.isna()
        feats.loc[bad, c] = np.nan
    return feats


def load_automorph_features(csv_path: str | Path, keywords: list[str] = KEYWORDS) -> pd.DataFrame:
    """Return one row per image: `image_stem` plus cleaned `am_*` feature columns."""
    df = pd.read_csv(csv_path)
    name_col = next((c for c in df.columns if c.lower() in {"name", "image", "filename", "image_id"}), df.columns[0])
    keep = [c for c in df.columns
            if c != name_col and not c.startswith(("Disc_", "Cup_", "CDR"))  # disc/cup size are not vessel features
            and any(k.lower() in c.lower() for k in keywords)]
    disc = [c for c in DISC_COLS if c in df.columns]
    feats = df[keep + disc].apply(pd.to_numeric, errors="coerce")
    feats = feats.mask(feats == -1)  # AutoMorph's "could not measure"
    for c in feats.columns:
        if c.startswith(("CRAE", "CRVE", "Disc_")):
            feats.loc[feats[c] <= 0, c] = np.nan

    # Raw per-zone files carry no suffix; add it so names match the merged file.
    suffix = _zone_suffix(csv_path)
    if suffix and not any(c.endswith(("_zone_b", "_zone_c")) for c in keep):
        feats = feats.rename(columns={c: c + suffix for c in keep})
        keep = [c + suffix for c in keep]
    feats = clean_avr(feats)

    out = pd.DataFrame({"image_stem": df[name_col].map(_stem)})
    for c in keep:
        out[f"am_{c}"] = feats[c]
    if len(disc) == 2:
        dd = feats[disc].mean(axis=1)
        out["am_disc_diameter"] = dd
        for c in keep:
            if c.startswith(("CRAE", "CRVE")):
                out[f"am_{c}_per_disc"] = feats[c] / dd
    return out.drop_duplicates("image_stem")


def merge_with_metadata(meta: pd.DataFrame, automorph: pd.DataFrame) -> pd.DataFrame:
    """Left-join AutoMorph features onto the metadata by filename stem, and report coverage."""
    meta = meta.copy()
    meta["image_stem"] = meta["filename"].map(_stem)
    merged = meta.merge(automorph, on="image_stem", how="left").drop(columns="image_stem")
    am_cols = [c for c in automorph.columns if c.startswith("am_")]
    core = [c for c in CORE_FEATURES if c in merged.columns]
    rows_in_file = int(merged["filename"].map(_stem).isin(automorph["image_stem"]).sum())
    with_core = int(merged[core].notna().any(axis=1).sum()) if core else 0
    with_any = int(merged[am_cols].notna().any(axis=1).sum()) if am_cols else 0
    print(f"AutoMorph: {rows_in_file} of {len(merged)} images are in the AutoMorph file; "
          f"{with_any} have any feature, {with_core} have a valid core feature (AVR or calibre/disc)")
    if rows_in_file == 0:
        raise ValueError("No AutoMorph rows matched any image. Check that the CSV's Name column holds "
                         "ODIR file names (e.g. 0_left.png) and that you passed the macula-centred file.")
    if core:
        print("  core features present:", ", ".join(core))
    if with_core < 0.5 * len(merged):
        warnings.warn(f"Only {with_core}/{len(merged)} images have a valid core AutoMorph feature.")
    return merged


def missing_by_label(df: pd.DataFrame, label: str, col: str = "am_AVR_Knudtson_zone_b") -> pd.Series:
    """Share of images without the feature, per label value. If it differs a lot between
    classes, 'missing' itself carries label information (as happened with the classical
    biomarkers), so impute before any model that can branch on NaN, and also report
    complete-case results (scripts/analyze_automorph.py)."""
    if col not in df.columns:
        return pd.Series(dtype=float)
    return df[col].isna().groupby(df[label]).mean()
