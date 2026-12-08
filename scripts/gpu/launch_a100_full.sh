#!/usr/bin/env bash
# Full ICML GPU Launch Script (Single A100 80GB or 2x A100 40GB / H100)
# Usage:
#   export HF_TOKEN="hf_..."   # Required for Meta-Llama-3-8B-Instruct
#   bash scripts/gpu/launch_a100_full.sh
set -euo pipefail

echo "=== SensorLLM-ICML Full GPU Suite ==="
nvidia-smi

# 1. Install full GPU dependencies (transformers, peft, accelerate, chronos, wandb)
uv pip install -e ".[gpu]"

# 2. Run 5-seed ICML suite across benchmarks
for DATASET in uci_har usc_had; do
  echo ">>> Running full ICML suite on ${DATASET}..."
  python scripts/run_icml_suite.py \
    --config configs/icml_full.yaml \
    --dataset "${DATASET}" \
    --out "results/logs/icml_full_${DATASET}.json"

  python scripts/generate_icml_artifacts.py \
    --results "results/logs/icml_full_${DATASET}.json" \
    --tables-dir "results/tables/${DATASET}" \
    --figures-dir "results/figures/${DATASET}"
done

echo "=== All GPU ICML runs complete! Tables & PDFs saved under results/ ==="
