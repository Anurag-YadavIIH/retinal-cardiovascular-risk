"""Merge AutoMorph outputs into the project's metadata table.

AutoMorph (https://github.com/rmaphoh/AutoMorph) runs quality grading, vessel
segmentation, artery/vein classification and optic-disc detection, then writes
feature CSVs (calibre, CRAE/CRVE/AVR, fractal dimension, tortuosity, density...).

Column names differ between AutoMorph versions, so instead of hard-coding them
we pick columns by keyword. Check what your run produced with `list_columns()`
and adjust KEYWORDS if needed.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

KEYWORDS = ["CRAE", "CRVE", "AVR", "Fractal", "Tortuosity", "Density", "Width"]


def list_columns(csv_path: str | Path) -> list[str]:
    return list(pd.read_csv(csv_path, nrows=1).columns)


def load_automorph_features(csv_path: str | Path, keywords: list[str] = KEYWORDS) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    name_col = next((c for c in df.columns if c.lower() in {"name", "image", "filename", "image_id"}), df.columns[0])
    keep = [c for c in df.columns if any(k.lower() in c.lower() for k in keywords)]
    out = df[[name_col, *keep]].rename(columns={name_col: "filename"})
    out["filename"] = out["filename"].astype(str).map(lambda s: Path(s).name)
    out.columns = ["filename"] + [f"am_{c}" for c in keep]
    return out


def merge_with_metadata(meta: pd.DataFrame, automorph: pd.DataFrame) -> pd.DataFrame:
    return meta.merge(automorph, on="filename", how="left")
