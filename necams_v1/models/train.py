"""
NECAMS — Training Loop with MLflow Experiment Tracking

Usage:
    python models/train.py --epochs 50 --batch-size 32 --lr 1e-4 --embed-dim 256
"""

import argparse
import json
from pathlib import Path

import mlflow
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from multimodal import NECAMSModel, FlarePredictionLoss, compute_metrics


# ─────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────

class SLEDataset(Dataset):
    """
    Loads preprocessed longitudinal SLE data from a parquet file.
    Each sample is a patient with T visits.
    """

    BIOMARKER_COLS = [
        "bm_anti_dsdna", "bm_complement_c3", "bm_complement_c4",
        "bm_crp", "bm_esr", "bm_platelet_count", "bm_proteinuria",
        "bm_wbc_count", "bm_lymphocyte_count", "bm_hemoglobin", "bm_ana_titre",
    ]

    def __init__(self, parquet_path: str, max_visits: int = 12):
        import pandas as pd
        df = pd.read_parquet(parquet_path)
        self.patients = []
        self.max_visits = max_visits

        for pid, group in df.groupby("patient_id"):
            group = group.sort_values("visit_time")
            n = len(group)
            biomarkers = group[self.BIOMARKER_COLS].values.astype(np.float32)
            labels     = group["flare_label"].values.astype(np.float32)
            # Use last visit label as the sequence label
            self.patients.append({
                "patient_id": pid,
                "biomarkers": biomarkers,
                "label":      labels[-1],
                "length":     min(n, max_visits),
            })

    def __len__(self):
        return len(self.patients)

    def __getitem__(self, idx):
        p  = self.patients[idx]
        T  = self.max_visits
        bm = np.zeros((T, len(self.BIOMARKER_COLS)), dtype=np.float32)
        length = p["length"]
        bm[:length] = p["biomarkers"][:length]
        return {
            "tabular_seq": torch.FloatTensor(bm),
            "lengths":     torch.LongTensor([length]),
            "label":       torch.FloatTensor([p["label"]]),
        }


# ─────────────────────────────────────────────
# TRAINING LOOP
# ─────────────────────────────────────────────

def train(args):
    mlflow.set_tracking_uri(args.mlflow_uri)
    mlflow.set_experiment("NECAMS_SLE_Flare_Prediction")

    with mlflow.start_run(run_name=f"necams_lr{args.lr}_emb{args.embed_dim}"):
        mlflow.log_params(vars(args))

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[Train] Device: {device}")

        # Data
        train_ds = SLEDataset(args.train_data)
        val_ds   = SLEDataset(args.val_data)
        train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  num_workers=2)
        val_dl   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=2)

        # Model
        model = NECAMSModel(
            tabular_dim=11,
            embed_dim=args.embed_dim,
            lstm_hidden=args.lstm_hidden,
        ).to(device)

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=1e-4
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=1e-6
        )
        criterion = FlarePredictionLoss(pos_weight=3.0)
        best_auroc = 0.0

        for epoch in range(args.epochs):
            # ── Train ──
            model.train()
            train_losses = []
            for batch in train_dl:
                tabular = batch["tabular_seq"].to(device)
                lengths = batch["lengths"].squeeze(1).to(device)
                labels  = batch["label"].squeeze(1).to(device)

                out  = model(tabular, lengths)
                loss = criterion(out["logits"], labels)

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                train_losses.append(loss.item())

            scheduler.step()

            # ── Validate ──
            model.eval()
            all_probs, all_labels = [], []
            with torch.no_grad():
                for batch in val_dl:
                    tabular = batch["tabular_seq"].to(device)
                    lengths = batch["lengths"].squeeze(1).to(device)
                    out     = model(tabular, lengths)
                    all_probs.extend(out["probability"].cpu().numpy())
                    all_labels.extend(batch["label"].squeeze(1).numpy())

            metrics = compute_metrics(
                np.array(all_probs), np.array(all_labels)
            )
            metrics["train_loss"] = float(np.mean(train_losses))

            mlflow.log_metrics(metrics, step=epoch)
            print(f"Epoch {epoch+1:3d} | loss={metrics['train_loss']:.4f} | "
                  f"AUROC={metrics['auroc']:.4f} | AUPRC={metrics['auprc']:.4f} | "
                  f"F1={metrics['f1']:.4f}")

            # ── Checkpoint ──
            if metrics["auroc"] > best_auroc:
                best_auroc = metrics["auroc"]
                ckpt_path  = Path(args.checkpoint_dir) / "best_model.pt"
                ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({
                    "epoch":       epoch,
                    "model_state": model.state_dict(),
                    "metrics":     metrics,
                    "args":        vars(args),
                }, ckpt_path)
                mlflow.log_artifact(str(ckpt_path))
                print(f"  ✓ New best AUROC: {best_auroc:.4f} — checkpoint saved")

        mlflow.log_metric("best_auroc", best_auroc)
        print(f"\n[Train] Complete. Best AUROC: {best_auroc:.4f}")


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train NECAMS SLE flare prediction model")
    p.add_argument("--train-data",    default="data/train.parquet")
    p.add_argument("--val-data",      default="data/val.parquet")
    p.add_argument("--checkpoint-dir",default="models/checkpoints")
    p.add_argument("--mlflow-uri",    default="http://localhost:5000")
    p.add_argument("--epochs",        type=int,   default=50)
    p.add_argument("--batch-size",    type=int,   default=32)
    p.add_argument("--lr",            type=float, default=1e-4)
    p.add_argument("--embed-dim",     type=int,   default=256)
    p.add_argument("--lstm-hidden",   type=int,   default=256)
    args = p.parse_args()
    train(args)
