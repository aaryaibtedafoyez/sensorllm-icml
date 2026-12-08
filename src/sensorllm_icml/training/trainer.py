"""Two-Stage Training Engine for SensorLLM / SensorLLM++ and HAR Baselines.

Supports:
  - Stage 1: Label-free Sensor-Language Alignment (SensorQA LM + InfoNCE Contrastive)
  - Stage 2: Task-Aware Tuning with Cosine LR schedule, grad clipping, and best-val checkpointing
  - Few-shot stratified subsampling (1%, 5%, 10%, 25%, 50%, 100%)
  - Robustness evaluation (missing channels, Gaussian noise, downsampling)
  - Inference latency & LLM token-count profiling for Pareto frontier plots
"""

from __future__ import annotations

import copy
import random
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from ..data.har_datasets import HARDataset, apply_sensor_corruptions
from ..eval.metrics import compute_classification_metrics
from ..models.sensorllm import SensorLLMModel


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_cfg: str = "auto") -> torch.device:
    if device_cfg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_cfg)


def make_stratified_subset(dataset: HARDataset, fraction: float, seed: int) -> Subset:
    if fraction >= 1.0:
        return Subset(dataset, list(range(len(dataset))))
    rng = np.random.default_rng(seed)
    y = dataset.y.numpy()
    indices: List[int] = []
    for cls in np.unique(y):
        cls_idx = np.where(y == cls)[0]
        rng.shuffle(cls_idx)
        k = max(2, int(round(len(cls_idx) * fraction)))
        indices.extend(cls_idx[:k].tolist())
    rng.shuffle(indices)
    return Subset(dataset, indices)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    channel_dropout_rate: float = 0.0,
    noise_sigma: float = 0.0,
    downsample_factor: int = 1,
    eval_seed: int = 0,
) -> Dict[str, object]:
    model.eval()
    all_preds: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []

    gen = torch.Generator(device=device)
    gen.manual_seed(eval_seed)

    t0 = time.perf_counter()
    n_samples = 0
    for batch in loader:
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        if channel_dropout_rate > 0.0 or noise_sigma > 0.0 or downsample_factor > 1:
            x = apply_sensor_corruptions(
                x,
                channel_dropout_rate=channel_dropout_rate,
                noise_sigma=noise_sigma,
                downsample_factor=downsample_factor,
                generator=gen,
            )
        logits = model(x)
        probs = F.softmax(logits, dim=-1)
        preds = logits.argmax(dim=-1)
        all_preds.append(preds.cpu().numpy())
        all_targets.append(y.cpu().numpy())
        all_probs.append(probs.cpu().numpy())
        n_samples += len(y)

    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    y_prob = np.concatenate(all_probs)
    metrics = compute_classification_metrics(y_true, y_pred, y_prob)
    metrics["latency_ms_per_sample"] = elapsed_ms / max(1, n_samples)
    metrics["y_true"] = y_true.tolist()
    metrics["y_pred"] = y_pred.tolist()
    return metrics


def train_and_evaluate_variant(
    model: nn.Module,
    train_ds: HARDataset,
    val_ds: HARDataset,
    test_ds: HARDataset,
    train_cfg: Dict[str, object],
    device: torch.device,
    seed: int = 42,
    label_fraction: float = 1.0,
    run_robustness: bool = False,
    eval_cfg: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Run Stage 1 (if SensorLLMModel with use_stage1=True) + Stage 2 + test evaluation."""
    set_seed(seed)
    model = model.to(device)

    batch_size = int(train_cfg["batch_size"])
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    wd = float(train_cfg.get("weight_decay", 1e-2))

    # Stage 1 always uses ALL unlabeled training sensor windows (label-free self-supervision!)
    stage1_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    stage2_subset = make_stratified_subset(train_ds, fraction=label_fraction, seed=seed)
    stage2_loader = DataLoader(stage2_subset, batch_size=min(batch_size, len(stage2_subset)), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    stage1_history: List[Dict[str, float]] = []
    t_start = time.perf_counter()

    # ---------------- STAGE 1: Sensor-Language Alignment ----------------
    if isinstance(model, SensorLLMModel) and model.cfg.use_stage1:
        s1_epochs = int(train_cfg["stage1_epochs"])
        opt_s1 = torch.optim.AdamW(model.parameters(), lr=float(train_cfg["lr_stage1"]), weight_decay=wd)
        sched_s1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s1, T_max=max(1, s1_epochs))

        for ep in range(s1_epochs):
            model.train()
            tot_loss, tot_lm, tot_c, steps = 0.0, 0.0, 0.0, 0
            for batch in stage1_loader:
                x = batch["x"].to(device)
                trend_tokens = batch["trend_tokens"].to(device)
                sem_target = batch["semantic_target"].to(device)

                opt_s1.zero_grad(set_to_none=True)
                out = model.forward_stage1(x, trend_tokens, sem_target)
                out["loss"].backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                opt_s1.step()

                tot_loss += float(out["loss"].item())
                tot_lm += float(out["lm_loss"].item())
                tot_c += float(out["contrast_loss"].item())
                steps += 1
            sched_s1.step()
            stage1_history.append(
                {
                    "epoch": ep + 1,
                    "loss": tot_loss / max(1, steps),
                    "lm_loss": tot_lm / max(1, steps),
                    "contrast_loss": tot_c / max(1, steps),
                }
            )

    # ---------------- STAGE 2: Task-Aware Tuning ----------------
    s2_epochs = int(train_cfg["stage2_epochs"])
    # Differential learning rate: gentler LR on Stage-1 aligned backbone, full LR on task head
    if isinstance(model, SensorLLMModel) and model.cfg.use_stage1:
        head_params = list(model.cls_head.parameters()) + list(model.cls_attn_pool.parameters())
        head_ids = {id(p) for p in head_params}
        backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
        opt_s2 = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": float(train_cfg["lr_stage2"]) * 0.5},
                {"params": head_params, "lr": float(train_cfg["lr_stage2"]) * 1.5},
            ],
            weight_decay=wd,
        )
    else:
        opt_s2 = torch.optim.AdamW(model.parameters(), lr=float(train_cfg["lr_stage2"]), weight_decay=wd)

    sched_s2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s2, T_max=max(1, s2_epochs))

    best_val_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())
    stage2_history: List[Dict[str, float]] = []

    for ep in range(s2_epochs):
        model.train()
        tot_loss, steps = 0.0, 0
        for batch in stage2_loader:
            x = batch["x"].to(device)
            y = batch["y"].to(device)

            opt_s2.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y, label_smoothing=0.05)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt_s2.step()

            tot_loss += float(loss.item())
            steps += 1
        sched_s2.step()

        val_metrics = evaluate_model(model, val_loader, device, eval_seed=seed)
        val_f1 = float(val_metrics["f1_macro"])
        stage2_history.append(
            {"epoch": ep + 1, "train_loss": tot_loss / max(1, steps), "val_f1_macro": val_f1}
        )
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    train_wall_sec = time.perf_counter() - t_start

    test_metrics = evaluate_model(model, test_loader, device, eval_seed=seed)
    n_params = sum(p.numel() for p in model.parameters())
    num_llm_tokens = int(getattr(model, "num_llm_tokens", 0))

    result: Dict[str, object] = {
        "seed": seed,
        "label_fraction": label_fraction,
        "best_val_f1_macro": best_val_f1,
        "test_f1_macro": float(test_metrics["f1_macro"]),
        "test_accuracy": float(test_metrics["accuracy"]),
        "test_ece": float(test_metrics["ece"]),
        "latency_ms_per_sample": float(test_metrics["latency_ms_per_sample"]),
        "num_params": n_params,
        "num_llm_tokens": num_llm_tokens,
        "train_wall_sec": train_wall_sec,
        "stage1_final_loss": stage1_history[-1]["loss"] if stage1_history else None,
        "y_true": test_metrics["y_true"],
        "y_pred": test_metrics["y_pred"],
    }

    # ---------------- ROBUSTNESS STRESS TESTS ----------------
    if run_robustness and eval_cfg is not None:
        rob: Dict[str, Dict[str, float]] = {"channel_dropout": {}, "noise_sigma": {}, "downsample": {}}
        for rate in eval_cfg.get("channel_dropout_rates", [0.0, 0.2, 0.4, 0.6]):
            m = evaluate_model(model, test_loader, device, channel_dropout_rate=float(rate), eval_seed=seed + 100)
            rob["channel_dropout"][str(rate)] = float(m["f1_macro"])
        for sig in eval_cfg.get("noise_sigmas", [0.0, 0.1, 0.25, 0.5]):
            m = evaluate_model(model, test_loader, device, noise_sigma=float(sig), eval_seed=seed + 200)
            rob["noise_sigma"][str(sig)] = float(m["f1_macro"])
        for fac in eval_cfg.get("downsample_factors", [1, 2, 4]):
            m = evaluate_model(model, test_loader, device, downsample_factor=int(fac), eval_seed=seed + 300)
            rob["downsample"][str(fac)] = float(m["f1_macro"])
        result["robustness"] = rob

    return result
