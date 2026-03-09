# Lancet Primary Care Demo

**OCT + Clinical dual-modal for cervical lesion triage**

Reproducibility code for the Lancet Primary Care submission. This demo contains only the core method components: **Depth-Resolved OCT Encoder** and **Stochastic Reliability Fusion** for OCT and clinical text (HPV, TCT, age).

## Clinical Value

1. Reduce over-biopsy rate in HPV+ women  
2. Improve OCT sensitivity  
3. Outperform HPV+TCT or TCT-alone triage  
4. Optimize cervical cancer screening workflow  

## Key Technical Components

| Component | Description |
|-----------|-------------|
| **Depth-Resolved OCT Encoder** | Slice-level CNN → depth GRU → depth attention pooling |
| **Clinical Encoder** | MLP encoding age, HPV, TCT one-hot (7-dim) |
| **Bimodal Stochastic Fusion** | Uncertainty modeling + reliability-weighted fusion (OCT + clinical) |
| **Classifier** | 2-class risk stratification |

## Data Format

- **CSV columns**: `ID`, `OCT`, `AGE`, `HPV清洗`, `TCT清洗`, `label`
- **OCT structure**: `{data_root}/internal_train/{train|val}/oct/{oct_id}/*.png`
- **Clinical**: age (normalized), HPV (0/1), TCT one-hot (ASC-US, ASC-H, LSIL, HSIL, SCC)

## Requirements

- PyTorch >= 1.10
- torchvision, pandas, numpy, scikit-learn, tqdm

## Usage

```bash
# Edit config.py to set data_root
# Default: /data2/hmy/VLM_Caus_Rm_Mics/data/5centers_multi_leave_centers_out

bash run_train.sh
# or
python training/train.py
```

## Directory Structure

```
Lancet_Primarycare/
├── models/
│   ├── oct_encoder.py       # Depth-resolved OCT encoder
│   ├── stochastic_fusion.py # Bimodal reliability fusion
│   ├── clinical_encoder.py  # Clinical feature encoder
│   └── lancet_model.py     # Main model
├── data/
│   └── dataset.py          # OCT + clinical dataset
├── training/
│   └── train.py            # Training script
├── config.py
├── run_train.sh
└── README.md
```

## Citation

If you use this code, please cite the corresponding Lancet Primary Care paper.
