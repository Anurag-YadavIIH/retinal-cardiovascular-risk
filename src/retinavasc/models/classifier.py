"""Image-only classifier and image+tabular fusion model."""
from __future__ import annotations

import torch
from torch import nn

from retinavasc.models.backbone import create_backbone


class ImageClassifier(nn.Module):
    def __init__(self, backbone: str, pretrained: bool = True, dropout: float = 0.2, retfound_weights=None):
        super().__init__()
        self.backbone, dim = create_backbone(backbone, pretrained, retfound_weights)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x)).squeeze(-1)


class FusionClassifier(nn.Module):
    """Late fusion: concat image embedding with (standardised) tabular biomarkers."""

    def __init__(self, backbone: str, n_tabular: int, hidden_dim: int = 128, pretrained: bool = True,
                 dropout: float = 0.2, retfound_weights=None):
        super().__init__()
        self.backbone, dim = create_backbone(backbone, pretrained, retfound_weights)
        self.tab_mlp = nn.Sequential(nn.Linear(n_tabular, hidden_dim // 2), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(dim + hidden_dim // 2, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1)
        )

    def forward(self, x: torch.Tensor, tab: torch.Tensor) -> torch.Tensor:
        z = torch.cat([self.backbone(x), self.tab_mlp(tab)], dim=1)
        return self.head(z).squeeze(-1)
