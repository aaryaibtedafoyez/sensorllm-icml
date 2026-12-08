"""Standard HAR & Time-Series Baselines for fair ICML comparison:
  - DeepConvLSTM (Ordóñez & Roggen, Sensors 2016)
  - PatchTST (Nie et al., ICLR 2023)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DeepConvLSTM(nn.Module):
    """Classic 4-conv + 2-LSTM HAR baseline."""

    def __init__(
        self,
        num_channels: int,
        num_classes: int,
        hidden_dim: int = 128,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(num_channels, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
        )
        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, num_classes)
        self.num_llm_tokens = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        h = self.conv(x).transpose(1, 2)  # (B, T, 128)
        out, _ = self.lstm(h)
        pooled = out[:, -1, :]
        return self.head(self.dropout(pooled))


class PatchTST(nn.Module):
    """Channel-independent Patch Transformer baseline (Nie et al., ICLR 2023)."""

    def __init__(
        self,
        num_channels: int,
        seq_len: int,
        num_classes: int,
        patch_size: int = 16,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        dropout: float = 0.15,
    ):
        super().__init__()
        assert seq_len % patch_size == 0, "seq_len must be divisible by patch_size"
        self.num_channels = num_channels
        self.patch_size = patch_size
        self.num_patches = seq_len // patch_size
        self.num_llm_tokens = num_channels * self.num_patches

        self.patch_proj = nn.Linear(patch_size, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, self.num_patches, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model * num_channels, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        B, C, T = x.shape
        patches = x.unfold(dimension=-1, size=self.patch_size, step=self.patch_size)  # (B, C, P, patch_size)
        h = self.patch_proj(patches).reshape(B * C, self.num_patches, -1) + self.pos_emb
        h = self.norm(self.encoder(h))
        pooled = h.mean(dim=1).reshape(B, C * h.shape[-1])
        return self.head(pooled)
