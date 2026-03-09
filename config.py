"""
Lancet Primary Care Demo - Configuration
OCT + Clinical dual-modal for cervical lesion triage
"""

from pathlib import Path
from dataclasses import dataclass


@dataclass
class LancetConfig:
    """Configuration for Lancet Primary Care model."""

    data_root: str = '/data2/hmy/VLM_Caus_Rm_Mics/data/5centers_multi_leave_centers_out'

    embed_dim: int = 256
    num_classes: int = 2
    oct_num_slices: int = 20
    clinical_dim: int = 7
    dropout: float = 0.3

    lambda_cls: float = 2.0
    lambda_uncertainty: float = 0.05

    batch_size: int = 8
    num_epochs: int = 30
    learning_rate: float = 1e-3
    weight_decay: float = 0.05
    num_workers: int = 4

    checkpoint_dir: str = 'checkpoints'
    log_dir: str = 'logs'

    def __post_init__(self):
        for d in [self.checkpoint_dir, self.log_dir]:
            Path(d).mkdir(parents=True, exist_ok=True)
