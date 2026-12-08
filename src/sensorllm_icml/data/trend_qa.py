"""Automatic Stage-1 Sensor-Language Alignment (SensorQA) generator.

Implements the label-free trend summarization mechanism from SensorLLM (arXiv:2410.10624)
and extends it with spectral-regime descriptors for dual-domain alignment:
  - Per-channel statistical trend regimes (static, rising, falling, oscillatory, high-impact)
  - Dominant spectral band (DC/static, low-freq gait 0.5-3Hz, high-freq vibration >3Hz)
  - Cross-axis energy ratio & jerk intensity

Produces both:
  1. Natural language QA prompts/answers (for LLaMA-3-8B / HuggingFace GPU runs)
  2. Compact discrete token sequences & dense semantic target embeddings (for fast MPS pilot
     and InfoNCE contrastive alignment).
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np
import torch


TREND_VOCAB = [
    "<pad>",
    "<bos>",
    "<eos>",
    "<ch_start>",
    "<ch_end>",
    "static",
    "low_variance",
    "moderate_motion",
    "vigorous_motion",
    "rising",
    "falling",
    "stable",
    "periodic_slow",
    "periodic_gait",
    "periodic_fast",
    "aperiodic",
    "low_jerk",
    "high_jerk",
    "gravity_aligned",
    "gravity_tilted",
    "gyro_calm",
    "gyro_active",
]
TOKEN_TO_ID = {tok: idx for idx, tok in enumerate(TREND_VOCAB)}


class TrendFeatureTokenizer:
    """Converts raw multi-channel motion windows into deterministic Stage-1 SensorQA tokens
    and natural-language descriptions without using any activity labels."""

    def __init__(self, sampling_rate_hz: float = 50.0):
        self.sampling_rate_hz = sampling_rate_hz
        self.vocab_size = len(TREND_VOCAB)

    def summarize_window_text(self, window: np.ndarray, channel_names: List[str] | None = None) -> Tuple[str, str]:
        """Return (question, answer) natural-language SensorQA pair for HuggingFace LLM Stage 1."""
        C, T = window.shape
        if channel_names is None:
            channel_names = [f"ch_{c}" for c in range(C)]

        clauses = []
        freqs = np.fft.rfftfreq(T, d=1.0 / self.sampling_rate_hz)
        for c in range(C):
            sig = window[c]
            std = float(np.std(sig))
            slope = float(np.mean(sig[T // 2 :]) - np.mean(sig[: T // 2]))
            fft_mag = np.abs(np.fft.rfft(sig - np.mean(sig)))
            dom_freq = float(freqs[int(np.argmax(fft_mag[1:]) + 1)]) if len(fft_mag) > 1 else 0.0

            motion_lvl = "static" if std < 0.08 else ("moderate" if std < 0.35 else "vigorous")
            trend_dir = "rising" if slope > 0.1 else ("falling" if slope < -0.1 else "stable")
            clauses.append(
                f"{channel_names[c]}: {motion_lvl} ({trend_dir}, std={std:.2f}, dom_freq={dom_freq:.1f}Hz)"
            )

        question = (
            "Analyze the multi-channel motion sensor stream and summarize each channel's "
            "temporal trend, intensity, and dominant oscillation frequency."
        )
        answer = "; ".join(clauses) + "."
        return question, answer

    def encode_batch_tokens(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorized label-free Stage-1 target generation for fast training.

        Args:
            X: array of shape (N, C, T)
        Returns:
            token_ids: int64 array of shape (N, S_txt) for generative LM loss
            semantic_vec: float32 array of shape (N, D_sem) normalized descriptor vector for InfoNCE
        """
        N, C, T = X.shape
        freqs = np.fft.rfftfreq(T, d=1.0 / self.sampling_rate_hz)

        # Basic channel statistics
        means = X.mean(axis=-1)  # (N, C)
        stds = X.std(axis=-1) + 1e-6  # (N, C)
        half = T // 2
        slopes = X[:, :, half:].mean(axis=-1) - X[:, :, :half].mean(axis=-1)
        jerk = np.abs(np.diff(X, axis=-1)).mean(axis=-1)  # (N, C)

        # Spectral statistics
        centered = X - means[:, :, None]
        fft_mag = np.abs(np.fft.rfft(centered, axis=-1))  # (N, C, F)
        fft_mag_ac = fft_mag[:, :, 1:]  # exclude DC
        dom_idx = np.argmax(fft_mag_ac, axis=-1) + 1
        dom_freq = freqs[dom_idx]  # (N, C)
        spec_energy = np.log1p((fft_mag_ac ** 2).mean(axis=-1))
        # Spectral entropy / periodicity indicator
        p = fft_mag_ac / (fft_mag_ac.sum(axis=-1, keepdims=True) + 1e-8)
        spec_peakiness = p.max(axis=-1)  # high -> periodic

        # Build compact semantic descriptor vector (N, 6*C) -> L2-normalized
        sem = np.concatenate(
            [means, np.log1p(stds), slopes, np.log1p(jerk), dom_freq / 10.0, spec_peakiness],
            axis=-1,
        ).astype(np.float32)
        sem = (sem - sem.mean(axis=0, keepdims=True)) / (sem.std(axis=0, keepdims=True) + 1e-6)
        norms = np.linalg.norm(sem, axis=-1, keepdims=True) + 1e-8
        sem = sem / norms

        # Build discrete trend token sequence: <bos> [motion, slope, periodicity, jerk] * min(C, 9) <eos>
        use_c = min(C, 9)
        seq_len = 2 + 4 * use_c
        tokens = np.full((N, seq_len), TOKEN_TO_ID["<pad>"], dtype=np.int64)
        tokens[:, 0] = TOKEN_TO_ID["<bos>"]
        tokens[:, -1] = TOKEN_TO_ID["<eos>"]

        # Quantile-adaptive thresholds across dataset (unsupervised)
        std_q1, std_q2 = np.quantile(stds, [0.33, 0.67])
        jerk_med = np.median(jerk)

        for c in range(use_c):
            base = 1 + 4 * c
            # Motion intensity token
            m_tok = np.where(
                stds[:, c] < std_q1,
                TOKEN_TO_ID["static"],
                np.where(stds[:, c] < std_q2, TOKEN_TO_ID["moderate_motion"], TOKEN_TO_ID["vigorous_motion"]),
            )
            # Slope token
            s_tok = np.where(
                slopes[:, c] > 0.08,
                TOKEN_TO_ID["rising"],
                np.where(slopes[:, c] < -0.08, TOKEN_TO_ID["falling"], TOKEN_TO_ID["stable"]),
            )
            # Periodicity token
            f_tok = np.where(
                spec_peakiness[:, c] < 0.12,
                TOKEN_TO_ID["aperiodic"],
                np.where(
                    dom_freq[:, c] < 1.2,
                    TOKEN_TO_ID["periodic_slow"],
                    np.where(dom_freq[:, c] < 3.5, TOKEN_TO_ID["periodic_gait"], TOKEN_TO_ID["periodic_fast"]),
                ),
            )
            # Jerk token
            j_tok = np.where(jerk[:, c] < jerk_med, TOKEN_TO_ID["low_jerk"], TOKEN_TO_ID["high_jerk"])

            tokens[:, base] = m_tok
            tokens[:, base + 1] = s_tok
            tokens[:, base + 2] = f_tok
            tokens[:, base + 3] = j_tok

        return tokens, sem


def generate_sensor_trend_targets(
    X: np.ndarray, sampling_rate_hz: float = 50.0
) -> Dict[str, torch.Tensor]:
    """Generate Stage-1 self-supervised SensorQA targets from raw sensor windows."""
    tokenizer = TrendFeatureTokenizer(sampling_rate_hz=sampling_rate_hz)
    tokens, sem = tokenizer.encode_batch_tokens(X)
    return {
        "trend_tokens": torch.from_numpy(tokens),
        "semantic_targets": torch.from_numpy(sem),
        "vocab_size": tokenizer.vocab_size,
        "semantic_dim": sem.shape[-1],
    }
