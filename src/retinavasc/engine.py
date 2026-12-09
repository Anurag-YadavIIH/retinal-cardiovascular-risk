"""Training / evaluation loops shared by image-only and fusion models."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from tqdm import tqdm


def _forward(model, batch, device):
    if len(batch) == 3:
        x, tab, y = batch
        return model(x.to(device), tab.to(device)), y.to(device)
    x, y = batch
    return model(x.to(device)), y.to(device)


def train_one_epoch(model, loader, optimizer, criterion: nn.Module, device) -> float:
    model.train()
    total, n = 0.0, 0
    for batch in tqdm(loader, desc="train", leave=False):
        logits, y = _forward(model, batch, device)
        loss = criterion(logits, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)
        n += len(y)
    return total / max(n, 1)


@torch.no_grad()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    ys, ps = [], []
    for batch in tqdm(loader, desc="eval", leave=False):
        logits, y = _forward(model, batch, device)
        ps.append(torch.sigmoid(logits).cpu().numpy())
        ys.append(y.cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps)
