"""ODIR-5K metadata loading and patient-grouped train/val/test splitting.

Expects the Kaggle release "Ocular Disease Recognition" (andrewmvd/ocular-disease-recognition-odir5k),
which ships `full_df.csv` (one row per image) and `preprocessed_images/`.

Columns used: ID (patient), Patient Age, Patient Sex, filename, and the 8 label
columns N, D, G, C, A, H, M, O. `H` = hypertension. Note the labels are
patient-level, so both eyes of a patient share them.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

LABEL_COLUMNS = ["N", "D", "G", "C", "A", "H", "M", "O"]


def load_odir(csv_path: str | Path, image_dir: str | Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    rename = {"ID": "patient_id", "Patient Age": "age", "Patient Sex": "sex"}
    df = df.rename(columns=rename)
    missing = {"patient_id", "age", "sex", "filename"} - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing expected columns: {missing}. Is this the Kaggle full_df.csv?")
    image_dir = Path(image_dir)
    df["image_path"] = df["filename"].map(lambda f: str(image_dir / f))
    df["eye"] = np.where(df["filename"].str.contains("left", case=False), "left", "right")
    df["sex_male"] = (df["sex"].astype(str).str.lower().str.startswith("m")).astype(int)
    df = df[df["image_path"].map(lambda p: Path(p).exists())].reset_index(drop=True)
    return df


def split_by_patient(
    df: pd.DataFrame, val_frac: float, test_frac: float, seed: int, label: str | None = None
) -> pd.DataFrame:
    """Add a `split` column (train/val/test) so no patient appears in two splits.

    With `label`, splits are also stratified on the patient-level label, so each
    split gets about the same share of positives. This matters for rare labels
    like H (~3% of ODIR images): an unstratified split can leave val with only a
    handful of positive patients. Stratified fold sizes are 1/round(1/frac), so
    15%/15% becomes about 14.3%/14.3%.
    """
    if label is not None and label in df.columns:
        return _stratified_split(df, val_frac, test_frac, seed, label)
    df = df.copy()
    groups = df["patient_id"]
    gss = GroupShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
    trainval_idx, test_idx = next(gss.split(df, groups=groups))
    df["split"] = "train"
    df.loc[df.index[test_idx], "split"] = "test"

    trainval = df.iloc[trainval_idx]
    rel_val = val_frac / (1 - test_frac)
    gss2 = GroupShuffleSplit(n_splits=1, test_size=rel_val, random_state=seed)
    _, val_idx = next(gss2.split(trainval, groups=trainval["patient_id"]))
    df.loc[trainval.index[val_idx], "split"] = "val"
    return df


def patient_folds(patient_ids, labels, k: int, seed: int) -> np.ndarray:
    """Assign each row a fold in 0..k-1, grouped by patient and stratified on the label.

    Positive and negative patients are shuffled separately and dealt round-robin
    into folds, so every fold gets the same number of positive patients (+/- 1).
    Plain numpy, so the result is identical across scikit-learn versions
    (StratifiedGroupKFold's shuffling differs between versions).
    """
    pid = pd.Series(np.asarray(patient_ids))
    y_pat = pd.Series(np.asarray(labels).astype(int)).groupby(pid.values).max()
    rng = np.random.default_rng(seed)
    fold_of, offset = {}, 0
    for cls in sorted(y_pat.unique(), reverse=True):  # rarer positives first
        pids = y_pat.index[y_pat == cls].to_numpy().copy()
        rng.shuffle(pids)
        for i, p in enumerate(pids):
            fold_of[p] = (i + offset) % k
        offset = (offset + len(pids)) % k  # keep fold sizes even overall
    return pid.map(fold_of).to_numpy()


def _stratified_split(df: pd.DataFrame, val_frac: float, test_frac: float, seed: int, label: str) -> pd.DataFrame:
    df = df.reset_index(drop=True).copy()
    n_test = max(2, round(1 / test_frac))
    test = patient_folds(df["patient_id"], df[label], n_test, seed) == 0
    df["split"] = np.where(test, "test", "train")

    tv = np.flatnonzero(~test)
    n_val = max(2, round((1 - test_frac) / val_frac))
    val = patient_folds(df["patient_id"].iloc[tv], df[label].iloc[tv], n_val, seed + 1) == 0
    df.loc[tv[val], "split"] = "val"
    return df


def describe(df: pd.DataFrame, label: str) -> str:
    lines = [f"{len(df)} images from {df['patient_id'].nunique()} patients"]
    if "split" in df:
        for s, g in df.groupby("split"):
            lines.append(f"  {s:5s}: {len(g):5d} images, {label}+ = {g[label].mean():.1%}")
    return "\n".join(lines)
