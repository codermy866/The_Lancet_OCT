"""
Lancet Primary Care Model
OCT + Clinical dual-modal for cervical lesion triage.

Key components:
1. Depth-resolved OCT encoder
2. Clinical feature encoder
3. Stochastic reliability fusion
4. Classifier
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional

from .oct_encoder import DepthResolvedOCTEncoder
from .stochastic_fusion import BimodalStochasticFusion
from .clinical_encoder import ClinicalEncoder


class LancetPrimaryCareModel(nn.Module):
    """
    Dual-modal model for Lancet Primary Care:
    OCT (depth-resolved) + Clinical (HPV, TCT, age) -> Risk stratification
    """

    def __init__(
        self,
        embed_dim: int = 256,
        num_classes: int = 2,
        oct_num_slices: int = 20,
        clinical_dim: int = 7,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.embed_dim = embed_dim

        self.oct_encoder = DepthResolvedOCTEncoder(
            num_slices=oct_num_slices,
            in_channels=3,
            embed_dim=embed_dim,
            slice_feat_dim=64,
            dropout=dropout,
        )

        self.clinical_encoder = ClinicalEncoder(
            input_dim=clinical_dim,
            embed_dim=embed_dim,
            dropout=dropout,
        )

        self.fusion = BimodalStochasticFusion(embed_dim=embed_dim)

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.LayerNorm(embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(embed_dim // 2, num_classes),
        )

    def forward(
        self,
        oct_volume: torch.Tensor,
        clinical_features: torch.Tensor,
        return_loss_components: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            oct_volume: [B, S, C, H, W]
            clinical_features: [B, 7] (age_norm, hpv, tct_onehot x5)
        """
        output = {}

        f_oct = self.oct_encoder(oct_volume)
        f_clin = self.clinical_encoder(clinical_features)

        f_fused, uncertainties = self.fusion(f_oct, f_clin)
        output['fusion_uncertainties'] = uncertainties

        logits = self.classifier(f_fused)
        output['pred'] = logits
        output['logits'] = logits

        if return_loss_components:
            loss_dict = {}
            loss_dict['L_uncertainty'] = torch.mean(torch.exp(torch.clamp(uncertainties, max=10.0)))
            output['loss_components'] = loss_dict

        return output
