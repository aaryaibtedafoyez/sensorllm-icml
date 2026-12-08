#!/usr/bin/env python3
"""Master ICML Experimental Suite Runner for SensorLLM (arXiv:2410.10624) & SensorLLM++.

Executes:
  1. Main Benchmark Comparison (multi-seed): DeepConvLSTM, PatchTST, SensorLLM-Base, SensorLLM++
  2. Controlled Ablation Study (multi-seed):
       - Abl_no_Spectral
       - Abl_no_Resampler
       - Abl_no_Contrastive
       - Abl_no_Stage1
       - Abl_no_ChDrop
  3. Robustness Stress Tests (SensorLLM-Base vs SensorLLM++):
       - Test-time Missing Channels (0%, 20%, 40%, 60%)
       - Additive Gaussian Sensor Noise (sigma = 0.0 .. 0.5)
       - Sampling-Rate Downsampling (1x, 2x, 4x)
  4. Few-Shot Label-Efficiency Curve (5%, 10%, 25%, 50%, 100% labeled data)

Saves full structured JSON results to `results/logs/<experiment_name>_results.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import yaml

from sensorllm_icml.data.har_datasets import load_dataset_by_name
from sensorllm_icml.models.sensorllm import SensorLLMConfig, build_model
from sensorllm_icml.training.trainer import resolve_device, train_and_evaluate_variant


MAIN_MODELS = ["DeepConvLSTM", "PatchTST", "SensorLLM-Base", "SensorLLM++"]
ABLATION_MODELS = [
    "Abl_no_Spectral",
    "Abl_no_Resampler",
    "Abl_no_Contrastive",
    "Abl_no_Stage1",
    "Abl_no_ChDrop",
]
FEWSHOT_MODELS = ["PatchTST", "SensorLLM-Base", "SensorLLM++"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SensorLLM ICML Experiment Suite")
    parser.add_argument("--config", type=str, default="configs/pilot_mps.yaml")
    parser.add_argument("--dataset", type=str, default="uci_har")
    parser.add_argument("--out", type=str, default="results/logs/pilot_mps_results.json")
    parser.add_argument("--skip-ablations", action="store_true")
    parser.add_argument("--skip-fewshot", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = resolve_device(cfg.get("device", "auto"))
    print(f"[ICML Suite] Device: {device} | Config: {args.config} | Dataset: {args.dataset}")

    ds_cfg = cfg["datasets"][args.dataset]
    data = load_dataset_by_name(ds_cfg["name"], ds_cfg["data_dir"], seed=cfg["seeds"][0])
    train_ds, val_ds, test_ds = data["train"], data["val"], data["test"]
    print(
        f"[Data] Loaded {args.dataset} ({data['source']}): "
        f"train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}, "
        f"C={data['num_channels']}, T={data['seq_len']}, classes={data['num_classes']}"
    )

    m_cfg = cfg["model"]
    base_model_cfg = SensorLLMConfig(
        num_channels=int(data["num_channels"]),
        seq_len=int(data["seq_len"]),
        num_classes=int(data["num_classes"]),
        vocab_size=int(train_ds.vocab_size),
        semantic_dim=int(train_ds.semantic_dim),
        d_model=int(m_cfg["d_model"]),
        n_heads=int(m_cfg["n_heads"]),
        n_layers=int(m_cfg["n_layers"]),
        patch_size=int(m_cfg["patch_size"]),
        num_latents=int(m_cfg["num_latents"]),
        dropout=float(m_cfg["dropout"]),
        channel_dropout_prob=float(m_cfg["channel_dropout_prob"]),
        contrastive_weight=float(m_cfg["contrastive_weight"]),
        contrastive_temp=float(m_cfg["contrastive_temp"]),
    )

    seeds: List[int] = [int(s) for s in cfg["seeds"]]
    train_cfg = cfg["training"]
    eval_cfg = cfg["evaluation"]

    results: Dict[str, object] = {
        "experiment_name": cfg["experiment_name"],
        "mode": cfg["mode"],
        "device": str(device),
        "dataset": args.dataset,
        "dataset_source": data["source"],
        "seeds": seeds,
        "main_benchmark": {},
        "ablations": {},
        "few_shot": {},
    }

    # 1. Main Benchmark + Robustness
    for variant in MAIN_MODELS:
        runs = []
        run_rob = variant in ("PatchTST", "SensorLLM-Base", "SensorLLM++")
        for seed in seeds:
            model = build_model(variant, base_model_cfg)
            res = train_and_evaluate_variant(
                model=model,
                train_ds=train_ds,
                val_ds=val_ds,
                test_ds=test_ds,
                train_cfg=train_cfg,
                device=device,
                seed=seed,
                label_fraction=1.0,
                run_robustness=run_rob,
                eval_cfg=eval_cfg,
            )
            runs.append(res)
            print(
                f"  [Main] {variant:16s} | seed={seed:4d} | "
                f"F1={res['test_f1_macro']:.2f}% | Acc={res['test_accuracy']:.2f}% | "
                f"ECE={res['test_ece']:.2f}% | Tokens={res['num_llm_tokens']} | "
                f"Time={res['train_wall_sec']:.1f}s"
            )
        results["main_benchmark"][variant] = runs

    # 2. Controlled Ablation Suite
    if not args.skip_ablations:
        for variant in ABLATION_MODELS:
            runs = []
            for seed in seeds:
                model = build_model(variant, base_model_cfg)
                res = train_and_evaluate_variant(
                    model=model,
                    train_ds=train_ds,
                    val_ds=val_ds,
                    test_ds=test_ds,
                    train_cfg=train_cfg,
                    device=device,
                    seed=seed,
                    label_fraction=1.0,
                    run_robustness=(variant in ("Abl_no_Resampler", "Abl_no_ChDrop")),
                    eval_cfg=eval_cfg,
                )
                runs.append(res)
                print(
                    f"  [Abl ] {variant:18s} | seed={seed:4d} | "
                    f"F1={res['test_f1_macro']:.2f}% | Tokens={res['num_llm_tokens']}"
                )
            results["ablations"][variant] = runs

    # 3. Few-Shot Label-Efficiency Curve (first 2 seeds for speed in pilot, all seeds in GPU)
    if not args.skip_fewshot:
        fs_seeds = seeds[:2] if cfg["mode"] == "pilot" else seeds
        fractions = [float(fr) for fr in eval_cfg["few_shot_fractions"] if float(fr) < 1.0]
        for variant in FEWSHOT_MODELS:
            results["few_shot"][variant] = {}
            for frac in fractions:
                frac_runs = []
                for seed in fs_seeds:
                    model = build_model(variant, base_model_cfg)
                    res = train_and_evaluate_variant(
                        model=model,
                        train_ds=train_ds,
                        val_ds=val_ds,
                        test_ds=test_ds,
                        train_cfg=train_cfg,
                        device=device,
                        seed=seed,
                        label_fraction=frac,
                        run_robustness=False,
                    )
                    # Strip per-sample predictions for compact JSON
                    res.pop("y_true", None)
                    res.pop("y_pred", None)
                    frac_runs.append(res)
                mean_f1 = sum(r["test_f1_macro"] for r in frac_runs) / len(frac_runs)
                print(f"  [FewS] {variant:16s} | frac={frac*100:4.0f}% | mean F1={mean_f1:.2f}%")
                results["few_shot"][variant][str(frac)] = frac_runs

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[ICML Suite] Saved complete results to {out_path}")


if __name__ == "__main__":
    main()
