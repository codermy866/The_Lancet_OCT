"""
Stochastic Reliability Fusion (OCT + Clinical, 2 modalities)
Lancet Primary Care Demo

Uncertainty modeling and reliability-weighted fusion for OCT and clinical features.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BimodalStochasticFusion(nn.Module):
    """
    Stochastic reliability fusion for OCT and clinical modalities only.
    """

    def __init__(self, embed_dim: int):
        super().__init__()
        self.embed_dim = embed_dim

        self.var_predictor_oct = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Linear(embed_dim // 2, 1)
        )
        self.var_predictor_clin = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Linear(embed_dim // 2, 1)
        )

        self.fusion_layer = nn.Linear(embed_dim * 2, embed_dim)

    def forward(
        self,
        feat_oct: torch.Tensor,
        feat_clin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            feat_oct: [B, D] OCT features
            feat_clin: [B, D] Clinical features
        Returns:
            fused_feat: [B, D]
            uncertainties: [B, 2] (logvar_oct, logvar_clin)
        """
        logvar_oct = self.var_predictor_oct(feat_oct)
        logvar_clin = self.var_predictor_clin(feat_clin)

        if self.training:
            eps_oct = torch.randn_like(feat_oct, device=feat_oct.device)
            eps_clin = torch.randn_like(feat_clin, device=feat_clin.device)
            feat_oct = feat_oct + eps_oct * torch.exp(0.5 * logvar_oct)
            feat_clin = feat_clin + eps_clin * torch.exp(0.5 * logvar_clin)

        uncertainties = torch.cat([logvar_oct, logvar_clin], dim=-1)
        reliability_weights = F.softmax(-uncertainties, dim=-1)

        w_oct = feat_oct * reliability_weights[:, 0:1]
        w_clin = feat_clin * reliability_weights[:, 1:2]

        fused_feat = self.fusion_layer(torch.cat([w_oct, w_clin], dim=-1))

        return fused_feat, uncertainties
