"""Full-Scale GPU Model Wrapper for NVIDIA A100/H100 ICML Runs.

Combines:
  - Frozen Chronos-T5 (`amazon/chronos-t5-base`) or patch encoder for raw time-series
  - Dual-Domain Spectral-Temporal Adapter + Cross-Channel Perceiver Resampler (SensorLLM++)
  - Pretrained Causal LLM (`meta-llama/Meta-Llama-3-8B-Instruct` or `Llama-3.2-3B-Instruct`)
    with PEFT LoRA in BF16.

Requires CUDA GPU (>=24 GB VRAM for 3B, >=40-80 GB VRAM for 8B) and optional `gpu` extras:
  `uv pip install -e ".[gpu]"`
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sensorllm import CrossChannelPerceiverResampler, SpectralTemporalChannelEncoder


@dataclass
class FullGPUSensorLLMConfig:
    lm_name: str = "meta-llama/Meta-Llama-3-8B-Instruct"
    num_channels: int = 9
    seq_len: int = 128
    num_classes: int = 6
    patch_size: int = 16
    sensor_dim: int = 768
    num_latents: int = 32
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    use_spectral: bool = True
    use_resampler: bool = True
    use_contrastive: bool = True
    channel_dropout_prob: float = 0.15
    contrastive_weight: float = 0.35
    contrastive_temp: float = 0.07


class FullGPUSensorLLM(nn.Module):
    """HuggingFace LLaMA + LoRA + SensorLLM++ Resampler for full ICML GPU runs."""

    def __init__(self, cfg: FullGPUSensorLLMConfig):
        super().__init__()
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from peft import LoraConfig, get_peft_model
        except ImportError as exc:
            raise ImportError(
                "Full GPU mode requires `transformers` and `peft`. "
                'Install on your GPU machine with: uv pip install -e ".[gpu]"'
            ) from exc

        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.lm_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        base_lm = AutoModelForCausalLM.from_pretrained(
            cfg.lm_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        lora_cfg = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        )
        self.llm = get_peft_model(base_lm, lora_cfg)
        lm_hidden = base_lm.config.hidden_size

        self.sensor_encoder = SpectralTemporalChannelEncoder(
            seq_len=cfg.seq_len,
            patch_size=cfg.patch_size,
            d_model=cfg.sensor_dim,
            use_spectral=cfg.use_spectral,
        )
        self.channel_emb = nn.Embedding(cfg.num_channels, cfg.sensor_dim)
        self.resampler = (
            CrossChannelPerceiverResampler(
                d_model=cfg.sensor_dim,
                num_latents=cfg.num_latents,
                n_heads=8,
            )
            if cfg.use_resampler
            else None
        )
        self.projector = nn.Sequential(
            nn.Linear(cfg.sensor_dim, lm_hidden),
            nn.GELU(),
            nn.Linear(lm_hidden, lm_hidden),
        )
        self.cls_head = nn.Linear(lm_hidden, cfg.num_classes)

    def encode_sensor_prefix(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T = x.shape
        tok = self.sensor_encoder(x)
        ch_ids = torch.arange(C, device=x.device)
        tok = tok + self.channel_emb(ch_ids).view(1, C, 1, -1)
        kv = tok.reshape(B, -1, self.cfg.sensor_dim)
        if self.resampler is not None:
            kv = self.resampler(kv)
        return self.projector(kv).to(torch.bfloat16)

    def forward_stage2(self, x: torch.Tensor) -> torch.Tensor:
        prefix = self.encode_sensor_prefix(x)
        out = self.llm.base_model.model.model(inputs_embeds=prefix)
        pooled = out.last_hidden_state.mean(dim=1).float()
        return self.cls_head(pooled)
