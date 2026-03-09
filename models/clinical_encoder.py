"""
Clinical Feature Encoder
Lancet Primary Care - encode age, HPV, TCT to embedding space.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ClinicalEncoder(nn.Module):
    """Encode clinical features (age, HPV, TCT one-hot) to embedding space."""

    def __init__(self, input_dim: int = 7, embed_dim: int = 256, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
