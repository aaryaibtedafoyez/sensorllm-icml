"""HAR Dataset loaders and corruption utilities for SensorLLM-ICML.

Supports:
  - UCI-HAR (official 9-channel raw inertial signals, 30 disjoint subjects, 6 classes)
  - USC-HAD (6-channel IMU, 14 subjects, 12 classes; LOSO-ready)
  - MHealth / PAMAP2 hooks for full GPU runs
  - Deterministic physics-grounded synthetic HAR benchmark fallback if offline
"""

from __future__ import annotations

import os
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .trend_qa import generate_sensor_trend_targets


UCI_HAR_URL = (
    "https://archive.ics.uci.edu/static/public/240/"
    "human+activity+recognition+using+smartphones.zip"
)
UCI_HAR_CHANNELS = [
    "body_acc_x",
    "body_acc_y",
    "body_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
]
UCI_HAR_CLASSES = [
    "Walking",
    "Walking Upstairs",
    "Walking Downstairs",
    "Sitting",
    "Standing",
    "Laying",
]


class HARDataset(Dataset):
    """PyTorch Dataset returning (x, y, trend_tokens, semantic_targets, subject_id)."""

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        subjects: Optional[np.ndarray] = None,
        sampling_rate_hz: float = 50.0,
        trend_targets: Optional[Dict[str, torch.Tensor]] = None,
    ):
        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.int64))
        if subjects is None:
            subjects = np.zeros(len(X), dtype=np.int64)
        self.subjects = torch.from_numpy(subjects.astype(np.int64))

        if trend_targets is None:
            trend_targets = generate_sensor_trend_targets(X, sampling_rate_hz=sampling_rate_hz)
        self.trend_tokens = trend_targets["trend_tokens"]
        self.semantic_targets = trend_targets["semantic_targets"]
        self.vocab_size = trend_targets["vocab_size"]
        self.semantic_dim = trend_targets["semantic_dim"]

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "x": self.X[idx],
            "y": self.y[idx],
            "trend_tokens": self.trend_tokens[idx],
            "semantic_target": self.semantic_targets[idx],
            "subject": self.subjects[idx],
        }


def _find_uci_har_root(data_dir: Path) -> Optional[Path]:
    for candidate in [
        data_dir / "UCI HAR Dataset",
        data_dir / "UCI_HAR_Dataset",
        data_dir,
    ]:
        if (candidate / "train" / "Inertial Signals").exists():
            return candidate
    return None


def download_uci_har(data_dir: Path) -> Optional[Path]:
    """Download and extract the official UCI-HAR dataset (~60 MB)."""
    root = _find_uci_har_root(data_dir)
    if root is not None:
        return root

    data_dir.mkdir(parents=True, exist_ok=True)
    outer_zip = data_dir / "uci_har_outer.zip"
    try:
        print(f"[Data] Downloading UCI-HAR from {UCI_HAR_URL} ...")
        urllib.request.urlretrieve(UCI_HAR_URL, outer_zip)
        with zipfile.ZipFile(outer_zip, "r") as zf:
            zf.extractall(data_dir)
        inner_zip = data_dir / "UCI HAR Dataset.zip"
        if inner_zip.exists():
            with zipfile.ZipFile(inner_zip, "r") as zf:
                zf.extractall(data_dir)
        return _find_uci_har_root(data_dir)
    except Exception as exc:
        print(f"[Data] Warning: Could not download UCI-HAR ({exc}).")
        return None


def _read_uci_split(root: Path, split: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    sig_dir = root / split / "Inertial Signals"
    channels = []
    for ch in UCI_HAR_CHANNELS:
        fpath = sig_dir / f"{ch}_{split}.txt"
        arr = np.loadtxt(fpath, dtype=np.float32)  # (N, 128)
        channels.append(arr)
    X = np.stack(channels, axis=1)  # (N, 9, 128)
    y = np.loadtxt(root / split / f"y_{split}.txt", dtype=np.int64) - 1  # 0-indexed
    subj = np.loadtxt(root / split / f"subject_{split}.txt", dtype=np.int64)
    return X, y, subj


def _generate_synthetic_har(
    n_train: int = 2400,
    n_test: int = 900,
    num_channels: int = 9,
    seq_len: int = 128,
    num_classes: int = 6,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Physics-inspired synthetic multi-channel IMU benchmark fallback (only if offline).

    Captures realistic cross-axis gravity orientation, gait harmonics, gyro coupling,
    and subject-specific amplitude/frequency shifts.
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 2.56, seq_len, dtype=np.float32)

    def make_split(n_samples: int, subj_ids: List[int]):
        X = np.zeros((n_samples, num_channels, seq_len), dtype=np.float32)
        y = rng.integers(0, num_classes, size=n_samples, dtype=np.int64)
        s = rng.choice(subj_ids, size=n_samples).astype(np.int64)

        # Subject-specific calibration shifts
        subj_freq = {sid: rng.uniform(0.88, 1.12) for sid in subj_ids}
        subj_gain = {sid: rng.uniform(0.85, 1.15) for sid in subj_ids}

        for i in range(n_samples):
            cls = int(y[i])
            sf = subj_freq[int(s[i])]
            sg = subj_gain[int(s[i])]
            phase = rng.uniform(0, 2 * np.pi)

            if cls == 0:  # Walking
                f = 1.85 * sf
                acc_x = 0.45 * sg * np.sin(2 * np.pi * f * t + phase)
                acc_y = 0.30 * sg * np.sin(4 * np.pi * f * t + phase + 0.5)
                acc_z = 0.25 * sg * np.cos(2 * np.pi * f * t + phase)
                gyro = 0.35 * sg * np.sin(2 * np.pi * f * t + phase + 0.8)
                grav = np.array([0.95, 0.15, 0.10])
            elif cls == 1:  # Walking Upstairs
                f = 1.55 * sf
                acc_x = 0.55 * sg * np.sin(2 * np.pi * f * t + phase) + 0.15 * np.sin(6 * np.pi * f * t)
                acc_y = 0.40 * sg * np.cos(2 * np.pi * f * t + phase)
                acc_z = 0.35 * sg * np.sin(4 * np.pi * f * t + phase)
                gyro = 0.50 * sg * np.cos(2 * np.pi * f * t + phase)
                grav = np.array([0.85, 0.35, 0.15])
            elif cls == 2:  # Walking Downstairs
                f = 2.15 * sf
                acc_x = 0.70 * sg * np.sin(2 * np.pi * f * t + phase)
                acc_y = 0.45 * sg * np.sin(4 * np.pi * f * t + phase + 1.1)
                acc_z = 0.40 * sg * np.cos(4 * np.pi * f * t + phase)
                gyro = 0.55 * sg * np.sin(2 * np.pi * f * t + phase - 0.6)
                grav = np.array([0.88, -0.25, 0.15])
            elif cls == 3:  # Sitting
                acc_x = 0.04 * np.sin(2 * np.pi * 0.4 * t + phase)
                acc_y = 0.04 * np.cos(2 * np.pi * 0.3 * t + phase)
                acc_z = 0.03 * np.sin(2 * np.pi * 0.5 * t)
                gyro = 0.05 * np.sin(2 * np.pi * 0.3 * t)
                grav = np.array([0.75, 0.55, 0.25])
            elif cls == 4:  # Standing
                acc_x = 0.05 * np.sin(2 * np.pi * 0.5 * t + phase)
                acc_y = 0.04 * np.cos(2 * np.pi * 0.4 * t + phase)
                acc_z = 0.04 * np.sin(2 * np.pi * 0.6 * t)
                gyro = 0.04 * np.cos(2 * np.pi * 0.4 * t)
                grav = np.array([0.96, 0.12, 0.12])
            else:  # Laying
                acc_x = 0.03 * np.sin(2 * np.pi * 0.25 * t + phase)
                acc_y = 0.03 * np.cos(2 * np.pi * 0.25 * t + phase)
                acc_z = 0.03 * np.sin(2 * np.pi * 0.2 * t)
                gyro = 0.03 * np.sin(2 * np.pi * 0.2 * t)
                grav = np.array([0.10, 0.20, 0.95])

            body = np.stack([acc_x, acc_y, acc_z], axis=0)
            gyro_3 = np.stack([gyro, 0.7 * np.roll(gyro, 4), 0.5 * np.roll(gyro, 8)], axis=0)
            total = body + grav[:, None]
            full = np.concatenate([body, gyro_3, total], axis=0)[:num_channels]
            noise = rng.normal(0.0, 0.12, size=full.shape).astype(np.float32)
            X[i] = full + noise
        return X, y, s

    X_tr, y_tr, s_tr = make_split(n_train, list(range(1, 22)))
    X_te, y_te, s_te = make_split(n_test, list(range(22, 31)))
    return X_tr, y_tr, s_tr, X_te, y_te, s_te


def load_uci_har(
    data_dir: str | Path = "data/uci_har",
    allow_download: bool = True,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, object]:
    """Load UCI-HAR with strict subject-disjoint train/val/test splits."""
    data_dir = Path(data_dir)
    root = _find_uci_har_root(data_dir)
    if root is None and allow_download:
        root = download_uci_har(data_dir)

    if root is not None:
        X_train_full, y_train_full, s_train_full = _read_uci_split(root, "train")
        X_test, y_test, s_test = _read_uci_split(root, "test")
        source = "uci_har_real"
    else:
        print("[Data] Falling back to physics-grounded synthetic HAR benchmark.")
        X_train_full, y_train_full, s_train_full, X_test, y_test, s_test = _generate_synthetic_har(
            seed=seed
        )
        source = "synthetic_har_fallback"

    # Subject-disjoint train / val split (no subject leakage!)
    rng = np.random.default_rng(seed)
    unique_subj = np.unique(s_train_full)
    rng.shuffle(unique_subj)
    n_val_subj = max(1, int(round(len(unique_subj) * val_ratio)))
    val_subjs = set(unique_subj[:n_val_subj].tolist())
    val_mask = np.isin(s_train_full, list(val_subjs))
    train_mask = ~val_mask

    X_train, y_train, s_train = X_train_full[train_mask], y_train_full[train_mask], s_train_full[train_mask]
    X_val, y_val, s_val = X_train_full[val_mask], y_train_full[val_mask], s_train_full[val_mask]

    # Standardize per-channel using training split statistics only
    mean = X_train.mean(axis=(0, 2), keepdims=True)
    std = X_train.std(axis=(0, 2), keepdims=True) + 1e-6
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    return {
        "train": HARDataset(X_train, y_train, s_train, sampling_rate_hz=50.0),
        "val": HARDataset(X_val, y_val, s_val, sampling_rate_hz=50.0),
        "test": HARDataset(X_test, y_test, s_test, sampling_rate_hz=50.0),
        "num_channels": X_train.shape[1],
        "seq_len": X_train.shape[2],
        "num_classes": 6,
        "class_names": UCI_HAR_CLASSES,
        "source": source,
    }


def load_usc_had(data_dir: str | Path = "data/usc_had", seed: int = 42) -> Dict[str, object]:
    """Loader for USC-HAD (expects preprocessed .npz from scripts/prepare_gpu_datasets.py)."""
    npz_path = Path(data_dir) / "usc_had_windows.npz"
    if not npz_path.exists():
        raise FileNotFoundError(
            f"USC-HAD preprocessed file not found at {npz_path}. "
            "Run `python scripts/prepare_gpu_datasets.py --dataset usc_had` on your GPU machine."
        )
    data = np.load(npz_path)
    return {
        "train": HARDataset(data["X_train"], data["y_train"], data["s_train"], sampling_rate_hz=100.0),
        "val": HARDataset(data["X_val"], data["y_val"], data["s_val"], sampling_rate_hz=100.0),
        "test": HARDataset(data["X_test"], data["y_test"], data["s_test"], sampling_rate_hz=100.0),
        "num_channels": int(data["X_train"].shape[1]),
        "seq_len": int(data["X_train"].shape[2]),
        "num_classes": int(len(np.unique(data["y_train"]))),
        "class_names": [f"Activity_{i}" for i in range(int(len(np.unique(data["y_train"]))))],
        "source": "usc_had_real",
    }


def load_dataset_by_name(name: str, data_dir: str | Path, seed: int = 42) -> Dict[str, object]:
    if name == "uci_har":
        return load_uci_har(data_dir=data_dir, seed=seed)
    if name == "usc_had":
        return load_usc_had(data_dir=data_dir, seed=seed)
    raise ValueError(f"Unsupported dataset: {name}")


def apply_sensor_corruptions(
    x: torch.Tensor,
    channel_dropout_rate: float = 0.0,
    noise_sigma: float = 0.0,
    downsample_factor: int = 1,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Apply ICML robustness stress tests at evaluation time.

    Args:
        x: tensor of shape (B, C, T)
    """
    out = x.clone()
    B, C, T = out.shape

    if downsample_factor > 1:
        # Subsample then linearly interpolate back (simulating lower sampling rate hardware)
        sub = out[:, :, ::downsample_factor]
        out = torch.nn.functional.interpolate(sub, size=T, mode="linear", align_corners=False)

    if noise_sigma > 0.0:
        noise = torch.randn(out.shape, device=out.device, dtype=out.dtype, generator=generator)
        out = out + noise_sigma * noise

    if channel_dropout_rate > 0.0:
        n_drop = int(round(C * channel_dropout_rate))
        if n_drop > 0:
            # Drop random channels per sample
            for b in range(B):
                perm = torch.randperm(C, device=out.device, generator=generator)
                out[b, perm[:n_drop], :] = 0.0

    return out
