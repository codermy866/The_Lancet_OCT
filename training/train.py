"""
Lancet Primary Care - Training Script
OCT + Clinical dual-modal for cervical lesion triage
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models import LancetPrimaryCareModel
from data.dataset import OCTClinicalDataset
from config import LancetConfig


def train_epoch(model, loader, criterion, optimizer, device, config, epoch):
    model.train()
    total_loss = 0.0
    all_preds, all_labels, all_probs = [], [], []

    for batch in tqdm(loader, desc=f'Epoch {epoch}'):
        oct_vol = batch['oct_volume'].to(device)
        clin_feat = batch['clinical_features'].to(device)
        labels = batch['label'].to(device)

        optimizer.zero_grad()
        outputs = model(oct_vol, clin_feat, return_loss_components=True)

        logits = outputs['pred']
        L_cls = criterion(logits, labels)
        total_loss_batch = config.lambda_cls * L_cls

        if 'L_uncertainty' in outputs.get('loss_components', {}):
            L_unc = outputs['loss_components']['L_uncertainty']
            total_loss_batch = total_loss_batch + config.lambda_uncertainty * L_unc

        total_loss_batch.backward()
        optimizer.step()

        total_loss += total_loss_batch.item()
        probs = F.softmax(logits, dim=1)
        preds = logits.argmax(dim=1)
        all_preds.extend(preds.detach().cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs[:, 1].detach().cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except Exception:
        auc = 0.0

    return total_loss / len(loader), acc, f1, auc


def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for batch in loader:
            oct_vol = batch['oct_volume'].to(device)
            clin_feat = batch['clinical_features'].to(device)
            labels = batch['label'].to(device)

            outputs = model(oct_vol, clin_feat, return_loss_components=False)
            logits = outputs['pred']
            loss = criterion(logits, labels)
            total_loss += loss.item()

            probs = F.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except Exception:
        auc = 0.0

    return total_loss / len(loader), acc, f1, auc


def main():
    config = LancetConfig()
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    data_root = Path(config.data_root)
    train_csv = data_root / 'train_labels.csv'
    val_csv = data_root / 'val_labels.csv'
    if not val_csv.exists():
        val_csv = data_root / 'temp_val_labels.csv'
    if not val_csv.exists():
        val_csv = train_csv

    train_ds = OCTClinicalDataset(
        csv_path=str(train_csv),
        data_root=str(config.data_root),
        oct_num_frames=config.oct_num_slices,
    )
    val_ds = OCTClinicalDataset(
        csv_path=str(val_csv),
        data_root=str(config.data_root),
        oct_num_frames=config.oct_num_slices,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )

    model = LancetPrimaryCareModel(
        embed_dim=config.embed_dim,
        num_classes=config.num_classes,
        oct_num_slices=config.oct_num_slices,
        clinical_dim=config.clinical_dim,
        dropout=config.dropout,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    best_auc = 0.0
    for epoch in range(1, config.num_epochs + 1):
        train_loss, train_acc, train_f1, train_auc = train_epoch(
            model, train_loader, criterion, optimizer, device, config, epoch
        )
        val_loss, val_acc, val_f1, val_auc = validate(model, val_loader, criterion, device)

        print(f"Epoch {epoch}: train_loss={train_loss:.4f} train_acc={train_acc:.4f} train_auc={train_auc:.4f} | "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_auc={val_auc:.4f}")

        if val_auc > best_auc:
            best_auc = val_auc
            torch.save(model.state_dict(), Path(config.checkpoint_dir) / 'best_model.pt')

    print(f"\nBest validation AUC: {best_auc:.4f}")


if __name__ == '__main__':
    main()
