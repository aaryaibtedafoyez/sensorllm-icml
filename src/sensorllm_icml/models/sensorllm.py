"""SensorLLM (arXiv:2410.10624) and SensorLLM++ (ICML Extension) unified architecture.

Supports clean, controlled ablations via SensorLLMConfig:
  - SensorLLM-Base:
      use_spectral=False, use_resampler=False, use_contrastive=False, channel_dropout_prob=0.0
      Channel-independent patch encoding + channel boundary special tokens + Stage-1 trend LM alignment.
  - SensorLLM++ (Ours):
      use_spectral=True, use_resampler=True, use_contrastive=True, channel_dropout_prob=0.15
      1. Dual-Domain (Temporal + rFFT Spectral) Channel Encoder
      2. Cross-Channel Perceiver Resampler (compresses C*P tokens -> M fixed latent motion tokens)
      3. Contrastive (InfoNCE) + Generative Stage-1 Alignment with Channel-Dropout Regularization
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .baselines import DeepConvLSTM, PatchTST


@dataclass
class SensorLLMConfig:
    num_channels: int = 9
    seq_len: int = 128
    num_classes: int = 6
    vocab_size: int = 22
    semantic_dim: int = 54
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 3
    patch_size: int = 16
    num_latents: int = 16
    dropout: float = 0.15
    # Novelty / ablation switches
    use_spectral: bool = True
    use_resampler: bool = True
    use_contrastive: bool = True
    use_stage1: bool = True
    channel_dropout_prob: float = 0.15
    contrastive_weight: float = 0.35
    contrastive_temp: float = 0.07


class SpectralTemporalChannelEncoder(nn.Module):
    """Encodes each sensor channel into temporal patch tokens, optionally fused with
    rFFT spectral (log-magnitude + phase) descriptors."""

    def __init__(self, seq_len: int, patch_size: int, d_model: int, use_spectral: bool = True, dropout: float = 0.1):
        super().__init__()
        assert seq_len % patch_size == 0
        self.seq_len = seq_len
        self.patch_size = patch_size
        self.num_patches = seq_len // patch_size
        self.use_spectral = use_spectral

        # Lightweight Chronos-style 1D conv stem + patch projection
        self.temporal_stem = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(16, 16, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.patch_proj = nn.Linear(16 * patch_size, d_model)
        self.patch_pos = nn.Parameter(torch.randn(1, 1, self.num_patches, d_model) * 0.02)

        if use_spectral:
            n_freq = seq_len // 2 + 1
            self.spec_mlp = nn.Sequential(
                nn.Linear(2 * n_freq, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
            )
            self.spec_gate = nn.Sequential(
                nn.Linear(2 * d_model, d_model),
                nn.Sigmoid(),
            )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args:
            x: (B, C, T)
        Returns:
            tokens: (B, C, P, D)
        """
        B, C, T = x.shape
        x_flat = x.reshape(B * C, 1, T)
        feat = self.temporal_stem(x_flat)  # (B*C, 16, T)
        feat = feat.reshape(B * C, 16, self.num_patches, self.patch_size)
        feat = feat.permute(0, 2, 1, 3).reshape(B, C, self.num_patches, 16 * self.patch_size)
        tok = self.patch_proj(feat) + self.patch_pos  # (B, C, P, D)

        if self.use_spectral:
            # Compute rFFT per channel: log(1 + |X|) and cos/sin phase energy
            spec = torch.fft.rfft(x, dim=-1)  # (B, C, F)
            mag = torch.log1p(torch.abs(spec))
            # Normalize magnitude per channel for scale stability
            mag = (mag - mag.mean(dim=-1, keepdim=True)) / (mag.std(dim=-1, keepdim=True) + 1e-5)
            phase_cos = torch.cos(torch.angle(spec))
            spec_in = torch.cat([mag, phase_cos], dim=-1)  # (B, C, 2F)
            spec_emb = self.spec_mlp(spec_in).unsqueeze(2).expand(-1, -1, self.num_patches, -1)
            gate = self.spec_gate(torch.cat([tok, spec_emb], dim=-1))
            tok = tok + gate * spec_emb

        return self.norm(tok)


class CrossChannelPerceiverResampler(nn.Module):
    """Cross-Channel Perceiver Resampler (Q-Former style).

    Compresses C * P channel tokens into M fixed latent motion tokens via cross-attention,
    explicitly capturing cross-axis physical coupling while reducing LLM token cost from
    O(C * P) to O(M) and handling missing/zeroed channels gracefully.
    """

    def __init__(self, d_model: int, num_latents: int = 16, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.num_latents = num_latents
        self.latents = nn.Parameter(torch.randn(1, num_latents, d_model) * 0.02)

        self.norm_q1 = nn.LayerNorm(d_model)
        self.norm_kv1 = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

        self.norm_sa = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, kv: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Args:
            kv: (B, N_tokens, D)
            key_padding_mask: optional bool mask (B, N_tokens), True = ignore (dropped channel)
        Returns:
            latents: (B, M, D)
        """
        B = kv.shape[0]
        q = self.latents.expand(B, -1, -1)
        attn_out, _ = self.cross_attn(
            self.norm_q1(q),
            self.norm_kv1(kv),
            self.norm_kv1(kv),
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        q = q + attn_out
        sa_out, _ = self.self_attn(self.norm_sa(q), self.norm_sa(q), self.norm_sa(q), need_weights=False)
        q = q + sa_out
        q = q + self.ffn(self.norm_ffn(q))
        return self.out_norm(q)


class SensorLLMModel(nn.Module):
    """Unified SensorLLM / SensorLLM++ two-stage model."""

    def __init__(self, cfg: SensorLLMConfig):
        super().__init__()
        self.cfg = cfg
        self.num_patches = cfg.seq_len // cfg.patch_size

        # 1. Sensor Encoder (Dual-Domain if use_spectral=True, Temporal-only if False)
        self.sensor_encoder = SpectralTemporalChannelEncoder(
            seq_len=cfg.seq_len,
            patch_size=cfg.patch_size,
            d_model=cfg.d_model,
            use_spectral=cfg.use_spectral,
            dropout=cfg.dropout,
        )
        self.channel_emb = nn.Embedding(cfg.num_channels, cfg.d_model)
        self.ch_start_tok = nn.Parameter(torch.randn(1, 1, 1, cfg.d_model) * 0.02)
        self.ch_end_tok = nn.Parameter(torch.randn(1, 1, 1, cfg.d_model) * 0.02)

        # 2. Sensor-to-LLM Connector: Perceiver Resampler vs. Channel Concatenation
        if cfg.use_resampler:
            self.resampler = CrossChannelPerceiverResampler(
                d_model=cfg.d_model,
                num_latents=cfg.num_latents,
                n_heads=cfg.n_heads,
                dropout=cfg.dropout,
            )
            self.num_llm_tokens = cfg.num_latents
        else:
            self.resampler = None
            # Original SensorLLM: C * (P + 2) with <ch_start> and <ch_end> tokens
            self.num_llm_tokens = cfg.num_channels * (self.num_patches + 2)

        self.sensor_to_lm = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )

        # 3. Causal LM Backbone (compact Transformer in pilot mode; LLaMA-3-8B in GPU wrapper)
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        max_pos = self.num_llm_tokens + 64
        self.lm_pos_emb = nn.Parameter(torch.randn(1, max_pos, cfg.d_model) * 0.02)
        lm_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_model * 4,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.lm_backbone = nn.TransformerEncoder(
            lm_layer, num_layers=cfg.n_layers, enable_nested_tensor=False
        )
        self.lm_norm = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size)

        # 4. Contrastive Alignment Projection Heads (Stage 1)
        self.sensor_contrast_proj = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.text_contrast_proj = nn.Sequential(
            nn.Linear(cfg.semantic_dim, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )

        # 5. Stage-2 Task-Aware Classification Head (Attention pooling + MLP)
        self.cls_attn_pool = nn.Linear(cfg.d_model, 1)
        self.cls_head = nn.Sequential(
            nn.LayerNorm(cfg.d_model),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model, cfg.num_classes),
        )

    def encode_sensor_tokens(
        self, x: torch.Tensor, apply_channel_dropout: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode raw (B, C, T) sensor stream into LLM-ready sensor tokens (B, L_s, D)."""
        B, C, T = x.shape
        device = x.device

        # Detect already-dead channels (all-zero from test-time sensor failure)
        dead_ch = (x.abs().sum(dim=-1) < 1e-6)  # (B, C)

        # Structured Channel-Dropout Regularization during training
        if apply_channel_dropout and self.training and self.cfg.channel_dropout_prob > 0.0:
            drop_mask = torch.rand(B, C, device=device) < self.cfg.channel_dropout_prob
            # Ensure at least 2 channels remain active per sample
            all_dropped = drop_mask.sum(dim=1) >= (C - 1)
            if all_dropped.any():
                drop_mask[all_dropped] = False
            x = x.masked_fill(drop_mask.unsqueeze(-1), 0.0)
            dead_ch = dead_ch | drop_mask

        tok = self.sensor_encoder(x)  # (B, C, P, D)
        ch_ids = torch.arange(C, device=device)
        tok = tok + self.channel_emb(ch_ids).view(1, C, 1, -1)

        if self.resampler is not None:
            kv = tok.reshape(B, C * self.num_patches, -1)
            # Mask out dead/dropped channels so cross-attention ignores missing sensors
            kv_mask = dead_ch.unsqueeze(-1).expand(-1, -1, self.num_patches).reshape(B, C * self.num_patches)
            # Safety: if every channel is dead, don't mask all keys (prevents NaN softmax)
            all_dead = kv_mask.all(dim=1)
            if all_dead.any():
                kv_mask[all_dead] = False
            sensor_tokens = self.resampler(kv, key_padding_mask=kv_mask)  # (B, M, D)
        else:
            # Original SensorLLM channel-boundary concatenation: <ch_start> patches <ch_end>
            ch_s = self.ch_start_tok.expand(B, C, 1, -1)
            ch_e = self.ch_end_tok.expand(B, C, 1, -1)
            wrapped = torch.cat([ch_s, tok, ch_e], dim=2)  # (B, C, P+2, D)
            sensor_tokens = wrapped.reshape(B, C * (self.num_patches + 2), -1)

        sensor_tokens = self.sensor_to_lm(sensor_tokens)
        pooled_sensor = sensor_tokens.mean(dim=1)
        return sensor_tokens, pooled_sensor

    def _causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1)

    def forward_stage1(
        self,
        x: torch.Tensor,
        trend_tokens: torch.Tensor,
        semantic_target: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Stage-1 Sensor-Language Alignment forward pass.

        Computes:
          - Generative SensorQA next-token prediction loss (L_LM)
          - Symmetric InfoNCE contrastive alignment loss (L_InfoNCE) if use_contrastive=True
        """
        sensor_tokens, pooled_sensor = self.encode_sensor_tokens(x, apply_channel_dropout=True)
        B, L_s, D = sensor_tokens.shape

        # Autoregressive teacher forcing: [sensor_tokens, trend_tokens[:-1]] -> predict trend_tokens[1:]
        txt_in = self.tok_emb(trend_tokens[:, :-1])  # (B, L_t-1, D)
        seq = torch.cat([sensor_tokens, txt_in], dim=1)  # (B, L_s + L_t - 1, D)
        L_total = seq.shape[1]
        seq = seq + self.lm_pos_emb[:, :L_total, :]

        # Prefix-LM mask: bidirectional over sensor tokens, causal over text tokens
        mask = self._causal_mask(L_total, x.device)
        mask[:L_s, :L_s] = False

        h = self.lm_norm(self.lm_backbone(seq, mask=mask))
        txt_h = h[:, L_s:, :]  # (B, L_t-1, D)
        logits = self.lm_head(txt_h)
        lm_loss = F.cross_entropy(
            logits.reshape(-1, self.cfg.vocab_size),
            trend_tokens[:, 1:].reshape(-1),
            ignore_index=0,  # <pad>
        )

        # Bidirectional InfoNCE contrastive alignment
        contrast_loss = torch.tensor(0.0, device=x.device)
        if self.cfg.use_contrastive:
            z_s = F.normalize(self.sensor_contrast_proj(pooled_sensor), dim=-1)
            z_t = F.normalize(self.text_contrast_proj(semantic_target), dim=-1)
            sim = torch.matmul(z_s, z_t.T) / self.cfg.contrastive_temp  # (B, B)
            labels = torch.arange(B, device=x.device)
            contrast_loss = 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels))

        total_loss = lm_loss + (self.cfg.contrastive_weight * contrast_loss if self.cfg.use_contrastive else 0.0)
        return {
            "loss": total_loss,
            "lm_loss": lm_loss.detach(),
            "contrast_loss": contrast_loss.detach(),
        }

    def forward_stage2(self, x: torch.Tensor, return_embedding: bool = False):
        """Stage-2 Task-Aware HAR Classification forward pass."""
        sensor_tokens, _ = self.encode_sensor_tokens(x, apply_channel_dropout=True)
        L_s = sensor_tokens.shape[1]
        seq = sensor_tokens + self.lm_pos_emb[:, :L_s, :]
        h = self.lm_norm(self.lm_backbone(seq))  # bidirectional over sensor prompt

        # Attention pooling over aligned LM hidden states
        attn_w = F.softmax(self.cls_attn_pool(h), dim=1)  # (B, L_s, 1)
        pooled = (h * attn_w).sum(dim=1)  # (B, D)
        logits = self.cls_head(pooled)
        if return_embedding:
            return logits, pooled
        return logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_stage2(x)


def build_model(variant: str, base_cfg: SensorLLMConfig) -> nn.Module:
    """Factory for all baselines, SensorLLM-Base, SensorLLM++, and ablations."""
    if variant == "DeepConvLSTM":
        return DeepConvLSTM(
            num_channels=base_cfg.num_channels,
            num_classes=base_cfg.num_classes,
            hidden_dim=base_cfg.d_model,
            dropout=base_cfg.dropout,
        )
    if variant == "PatchTST":
        return PatchTST(
            num_channels=base_cfg.num_channels,
            seq_len=base_cfg.seq_len,
            num_classes=base_cfg.num_classes,
            patch_size=base_cfg.patch_size,
            d_model=base_cfg.d_model,
            n_heads=base_cfg.n_heads,
            n_layers=base_cfg.n_layers,
            dropout=base_cfg.dropout,
        )

    cfg = SensorLLMConfig(**vars(base_cfg))
    if variant == "SensorLLM-Base":
        cfg.use_spectral = False
        cfg.use_resampler = False
        cfg.use_contrastive = False
        cfg.use_stage1 = True
        cfg.channel_dropout_prob = 0.0
    elif variant == "SensorLLM++":
        cfg.use_spectral = True
        cfg.use_resampler = True
        cfg.use_contrastive = True
        cfg.use_stage1 = True
    elif variant == "Abl_no_Spectral":
        cfg.use_spectral = False
    elif variant == "Abl_no_Resampler":
        cfg.use_resampler = False
    elif variant == "Abl_no_Contrastive":
        cfg.use_contrastive = False
    elif variant == "Abl_no_Stage1":
        cfg.use_stage1 = False
    elif variant == "Abl_no_ChDrop":
        cfg.channel_dropout_prob = 0.0
    else:
        raise ValueError(f"Unknown model variant: {variant}")

    return SensorLLMModel(cfg)
