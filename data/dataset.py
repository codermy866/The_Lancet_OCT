"""
OCT + Clinical Dataset for Lancet Primary Care
Dual-modal only: OCT volume + clinical features (HPV, TCT, age)
"""

from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


def build_clinical_features(row, device=None) -> torch.Tensor:
    """
    Build 7-dim clinical vector: [age/100, hpv, tct_onehot(5)].
    """
    age = float(row.get('AGE', row.get('age', 50)))
    if pd.isna(age):
        age = 50.0
    age_norm = age / 100.0

    hpv_val = row.get('HPV清洗', row.get('hpv', 0))
    if pd.isna(hpv_val):
        hpv = 0.0
    elif isinstance(hpv_val, (int, float)):
        hpv = 1.0 if float(hpv_val) > 0 else 0.0
    else:
        hpv = 1.0 if any(k in str(hpv_val).lower() for k in ['16', '18', 'positive', '阳性', '高危', '1']) else 0.0

    tct_str = str(row.get('TCT清洗', row.get('tct', 'NILM'))).upper() if pd.notna(row.get('TCT清洗', row.get('tct'))) else 'NILM'
    tct_onehot = [0.0, 0.0, 0.0, 0.0, 0.0]
    if 'ASC-US' in tct_str:
        tct_onehot[0] = 1.0
    elif 'ASC-H' in tct_str:
        tct_onehot[1] = 1.0
    elif 'LSIL' in tct_str:
        tct_onehot[2] = 1.0
    elif 'HSIL' in tct_str:
        tct_onehot[3] = 1.0
    elif 'SCC' in tct_str or '癌' in tct_str:
        tct_onehot[4] = 1.0

    return torch.tensor([age_norm, hpv, *tct_onehot], dtype=torch.float32)


class OCTClinicalDataset(Dataset):
    """
    OCT + Clinical dataset.
    CSV columns: ID, OCT, AGE, HPV清洗, TCT清洗, label
    """

    def __init__(
        self,
        csv_path: str,
        data_root: str,
        oct_num_frames: int = 20,
        transform=None,
    ):
        self.csv_path = Path(csv_path)
        self.data_root = Path(data_root)
        self.oct_num_frames = oct_num_frames
        self.transform = transform or transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

        try:
            self.df = pd.read_csv(csv_path, encoding='utf-8')
        except Exception:
            self.df = pd.read_csv(csv_path, encoding='gbk')

        self.df = self.df.rename(columns={
            'OCT': 'oct_id',
            'AGE': 'age',
            'HPV清洗': 'hpv',
            'TCT清洗': 'tct',
            'ID': 'patient_id',
        })

        if 'oct_paths' not in self.df.columns:
            self._build_oct_paths()

    def _build_oct_paths(self):
        if 'train' in str(self.csv_path).lower() or 'train_labels' in str(self.csv_path):
            oct_base = self.data_root / 'internal_train' / 'train' / 'oct'
        else:
            oct_base = self.data_root / 'internal_train' / 'val' / 'oct'
            if not oct_base.exists():
                oct_base = self.data_root / 'internal_train' / 'train' / 'oct'

        oct_paths_list = []
        for _, row in self.df.iterrows():
            oct_id = str(row['oct_id'])
            oct_dir = oct_base / oct_id
            if oct_dir.exists():
                oct_files = sorted(glob.glob(str(oct_dir / '*.png')) + glob.glob(str(oct_dir / '*.jpg')))
                oct_paths_list.append(oct_files)
            else:
                oct_paths_list.append([])

        self.df['_oct_paths'] = oct_paths_list

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        oct_paths = row['_oct_paths'] if '_oct_paths' in row else row.get('oct_paths', '')
        if isinstance(oct_paths, str):
            oct_paths = [p.strip() for p in oct_paths.split(';') if p.strip()]

        target_frames = self.oct_num_frames
        frames = []
        if oct_paths:
            if len(oct_paths) >= target_frames:
                idx_arr = np.linspace(0, len(oct_paths) - 1, target_frames, dtype=int)
                selected = [oct_paths[i] for i in idx_arr]
            else:
                selected = oct_paths
                while len(selected) < target_frames:
                    selected.extend(oct_paths)
                selected = selected[:target_frames]

            for fp in selected:
                try:
                    img = Image.open(fp).convert('RGB').resize((224, 224))
                    img = self.transform(img)
                    frames.append(img)
                except Exception:
                    frames.append(torch.zeros(3, 224, 224))
        else:
            frames = [torch.zeros(3, 224, 224)] * target_frames

        oct_volume = torch.stack(frames)

        clinical_features = build_clinical_features(row)
        label = int(row['label'])

        return {
            'oct_volume': oct_volume,
            'clinical_features': clinical_features,
            'label': torch.tensor(label, dtype=torch.long),
        }
