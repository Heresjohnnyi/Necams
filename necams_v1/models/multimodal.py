"""
NECAMS — Neuro-Causal Multimodal System
Multimodal Neural Architecture for SLE Flare Prediction

Architecture:
  - Image Encoder   : ResNet-50 CNN backbone
  - Text Encoder    : ClinicalBERT Transformer
  - Tabular Encoder : MLP with batch normalisation
  - Temporal Model  : Bidirectional LSTM over visit trajectories
  - Fusion          : Gated cross-modal attention
  - Prediction Head : Binary classifier with calibrated probabilities
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from transformers import AutoModel, AutoTokenizer
from typing import Optional, Dict, Tuple
import numpy as np


# ─────────────────────────────────────────────
# 1. IMAGE ENCODER  (ResNet-50 backbone)
# ─────────────────────────────────────────────

class ImageEncoder(nn.Module):
    """
    CNN encoder for lupus-related medical images.
    Uses a pretrained ResNet-50 with a learnable projection head.
    """

    def __init__(self, embed_dim: int = 256, freeze_backbone: bool = False):
        super().__init__()
        backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        # Remove the classification head
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
        self.projection = nn.Sequential(
            nn.Linear(2048, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 3, H, W)
        feats = self.backbone(x).squeeze(-1).squeeze(-1)   # (B, 2048)
        return self.projection(feats)                       # (B, embed_dim)


# ─────────────────────────────────────────────
# 2. TEXT ENCODER  (ClinicalBERT)
# ─────────────────────────────────────────────

class TextEncoder(nn.Module):
    """
    Transformer encoder for clinical notes using ClinicalBERT.
    Pools the [CLS] token and projects to a shared embedding space.
    """

    CHECKPOINT = "emilyalsentzer/Bio_ClinicalBERT"

    def __init__(self, embed_dim: int = 256, freeze_layers: int = 8):
        super().__init__()
        self.bert = AutoModel.from_pretrained(self.CHECKPOINT)
        # Freeze the lower N transformer layers
        for i, layer in enumerate(self.bert.encoder.layer):
            if i < freeze_layers:
                for p in layer.parameters():
                    p.requires_grad = False
        self.projection = nn.Sequential(
            nn.Linear(768, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, embed_dim),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_token = outputs.last_hidden_state[:, 0, :]   # (B, 768)
        return self.projection(cls_token)                 # (B, embed_dim)


# ─────────────────────────────────────────────
# 3. TABULAR ENCODER  (MLP + BatchNorm)
# ─────────────────────────────────────────────

class TabularEncoder(nn.Module):
    """
    MLP encoder for structured biomarker panel data.
    Input features include: ANA titre, Anti-dsDNA, C3, C4,
    CRP, ESR, platelet count, proteinuria, SLEDAI components.
    """

    BIOMARKER_FEATURES = [
        "ana_titre", "anti_dsdna", "complement_c3", "complement_c4",
        "crp", "esr", "platelet_count", "proteinuria",
        "wbc_count", "lymphocyte_count", "hemoglobin",
    ]

    def __init__(self, input_dim: int = 11, embed_dim: int = 256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, input_dim)
        return self.encoder(x)   # (B, embed_dim)


# ─────────────────────────────────────────────
# 4. GATED CROSS-MODAL ATTENTION FUSION
# ─────────────────────────────────────────────

class GatedFusion(nn.Module):
    """
    Fuses image, text, and tabular embeddings via gated cross-modal attention.
    Each modality learns to gate how much it attends to others.
    Missing modalities are masked with a learned null embedding.
    """

    def __init__(self, embed_dim: int = 256, num_heads: int = 4):
        super().__init__()
        self.embed_dim = embed_dim
        # Null embeddings for missing modalities
        self.null_image = nn.Parameter(torch.zeros(1, embed_dim))
        self.null_text  = nn.Parameter(torch.zeros(1, embed_dim))

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            batch_first=True,
            dropout=0.1,
        )
        self.gate = nn.Sequential(
            nn.Linear(embed_dim * 3, 3),
            nn.Softmax(dim=-1),
        )
        self.proj = nn.Sequential(
            nn.Linear(embed_dim * 3, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    def forward(
        self,
        tabular_emb: torch.Tensor,
        image_emb: Optional[torch.Tensor] = None,
        text_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B = tabular_emb.size(0)

        if image_emb is None:
            image_emb = self.null_image.expand(B, -1)
        if text_emb is None:
            text_emb = self.null_text.expand(B, -1)

        # Stack modalities as sequence for cross-attention
        seq = torch.stack([tabular_emb, image_emb, text_emb], dim=1)  # (B, 3, D)
        attended, _ = self.cross_attn(seq, seq, seq)                   # (B, 3, D)

        flat = attended.reshape(B, -1)                                 # (B, 3*D)
        gates = self.gate(flat).unsqueeze(-1)                          # (B, 3, 1)
        gated = (attended * gates).reshape(B, -1)                      # (B, 3*D)
        return self.proj(gated)                                         # (B, D)


# ─────────────────────────────────────────────
# 5. TEMPORAL MODEL  (BiLSTM over visits)
# ─────────────────────────────────────────────

class TemporalEncoder(nn.Module):
    """
    Bidirectional LSTM captures longitudinal patient trajectories.
    Input is a sequence of fused embeddings from T clinical visits.
    """

    def __init__(self, embed_dim: int = 256, hidden_dim: int = 256, num_layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.3,
        )
        self.attn_pool = nn.Linear(hidden_dim * 2, 1)
        self.norm = nn.LayerNorm(hidden_dim * 2)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # x: (B, T, embed_dim);  lengths: (B,) — actual visit counts
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        lstm_out, _ = self.lstm(packed)
        output, _ = nn.utils.rnn.pad_packed_sequence(lstm_out, batch_first=True)
        # (B, T, hidden_dim*2)

        # Temporal attention pooling
        scores = self.attn_pool(output).squeeze(-1)          # (B, T)
        mask = torch.arange(output.size(1), device=x.device).unsqueeze(0) >= lengths.unsqueeze(1)
        scores = scores.masked_fill(mask, -1e9)
        weights = F.softmax(scores, dim=-1).unsqueeze(-1)    # (B, T, 1)
        context = (output * weights).sum(dim=1)              # (B, hidden_dim*2)
        return self.norm(context)


# ─────────────────────────────────────────────
# 6. PREDICTION HEAD  (calibrated classifier)
# ─────────────────────────────────────────────

class PredictionHead(nn.Module):
    """
    Binary classifier predicting SLE flare probability.
    Uses temperature scaling for probability calibration.
    """

    def __init__(self, input_dim: int = 512):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(128, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        # Learnable temperature for calibration
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        logits = self.classifier(x)                              # (B, 1)
        calibrated_logits = logits / self.temperature.clamp(min=0.1)
        prob = torch.sigmoid(calibrated_logits).squeeze(-1)     # (B,)
        return {
            "logits": logits.squeeze(-1),
            "probability": prob,
            "risk_level": self._risk_level(prob),
        }

    @staticmethod
    def _risk_level(prob: torch.Tensor) -> torch.Tensor:
        """Discretise probability into 0=low, 1=moderate, 2=high."""
        return torch.where(prob < 0.35, torch.zeros_like(prob),
               torch.where(prob < 0.65, torch.ones_like(prob),
               torch.full_like(prob, 2.0))).long()


# ─────────────────────────────────────────────
# 7. NECAMS FULL MODEL
# ─────────────────────────────────────────────

class NECAMSModel(nn.Module):
    """
    Complete NECAMS multimodal SLE flare prediction model.

    Forward pass supports:
      - Full multimodal input  (tabular + image + text)
      - Tabular-only           (image_inputs=None, text_inputs=None)
      - Any modality subset

    Returns a dict with probability, logits, risk_level, and embeddings
    for SHAP attribution.
    """

    def __init__(
        self,
        tabular_dim: int = 11,
        embed_dim: int = 256,
        lstm_hidden: int = 256,
        freeze_image_backbone: bool = True,
        freeze_text_layers: int = 8,
    ):
        super().__init__()
        self.image_encoder   = ImageEncoder(embed_dim, freeze_image_backbone)
        self.text_encoder    = TextEncoder(embed_dim, freeze_text_layers)
        self.tabular_encoder = TabularEncoder(tabular_dim, embed_dim)
        self.fusion          = GatedFusion(embed_dim)
        self.temporal        = TemporalEncoder(embed_dim, lstm_hidden)
        self.head            = PredictionHead(lstm_hidden * 2)

    def forward(
        self,
        tabular_seq: torch.Tensor,           # (B, T, tabular_dim)
        lengths: torch.Tensor,               # (B,)
        image_seq: Optional[torch.Tensor] = None,        # (B, T, 3, H, W)
        input_ids_seq: Optional[torch.Tensor] = None,   # (B, T, seq_len)
        attention_mask_seq: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:

        B, T, _ = tabular_seq.shape
        fused_sequence = []

        for t in range(T):
            tab = self.tabular_encoder(tabular_seq[:, t, :])

            img = self.image_encoder(image_seq[:, t]) \
                  if image_seq is not None else None

            txt = self.text_encoder(
                input_ids_seq[:, t],
                attention_mask_seq[:, t],
            ) if input_ids_seq is not None else None

            fused = self.fusion(tab, img, txt)   # (B, embed_dim)
            fused_sequence.append(fused)

        # Stack into (B, T, embed_dim)
        seq_tensor = torch.stack(fused_sequence, dim=1)

        # BiLSTM temporal encoding
        temporal_emb = self.temporal(seq_tensor, lengths)   # (B, lstm_hidden*2)

        # Prediction
        output = self.head(temporal_emb)
        output["temporal_embedding"] = temporal_emb
        return output


# ─────────────────────────────────────────────
# 8. LOSS & METRICS
# ─────────────────────────────────────────────

class FlarePredictionLoss(nn.Module):
    """
    Combined loss: BCE + focal component for class imbalance.
    SLE flares are rare (~20-30% of visits), so focal weighting helps.
    """

    def __init__(self, pos_weight: float = 3.0, focal_gamma: float = 2.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(pos_weight)
        )
        self.gamma = focal_gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets.float())
        # Focal weighting
        prob = torch.sigmoid(logits)
        p_t  = torch.where(targets == 1, prob, 1 - prob)
        focal_weight = (1 - p_t) ** self.gamma
        return (focal_weight.detach() * bce_loss).mean()


def compute_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    from sklearn.metrics import (
        roc_auc_score, average_precision_score,
        f1_score, precision_score, recall_score,
    )
    preds = (probs >= threshold).astype(int)
    return {
        "auroc":     float(roc_auc_score(labels, probs)),
        "auprc":     float(average_precision_score(labels, probs)),
        "f1":        float(f1_score(labels, preds, zero_division=0)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall":    float(recall_score(labels, preds, zero_division=0)),
    }
