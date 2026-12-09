"""PyTorch Dataset for fundus images (+ optional tabular features for fusion)."""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T

from retinavasc.preprocessing.fundus import crop_to_fundus

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(image_size: int, train: bool) -> T.Compose:
    if train:
        aug = [
            T.RandomResizedCrop(image_size, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
            T.RandomHorizontalFlip(),
            T.RandomRotation(15),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        ]
    else:
        aug = [T.Resize(image_size), T.CenterCrop(image_size)]
    return T.Compose([T.ToPILImage(), *aug, T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def read_rgb(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


class FundusDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        label: str,
        image_size: int = 224,
        train: bool = False,
        tabular_cols: list[str] | None = None,
        tabular_stats: tuple[pd.Series, pd.Series] | None = None,
    ):
        self.df = df.reset_index(drop=True)
        self.label = label
        self.tf = build_transforms(image_size, train)
        self.tabular_cols = tabular_cols or []
        if self.tabular_cols:
            tab = self.df[self.tabular_cols].astype(float)
            mean, std = tabular_stats if tabular_stats else (tab.mean(), tab.std().replace(0, 1))
            self.tab_mean, self.tab_std = mean, std
            self.tab = ((tab - mean) / std).fillna(0.0).to_numpy(np.float32)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        img = crop_to_fundus(read_rgb(row["image_path"]))
        x = self.tf(img)
        y = torch.tensor(float(row[self.label]))
        if self.tabular_cols:
            return x, torch.from_numpy(self.tab[i]), y
        return x, y
