#!/bin/bash
#SBATCH --job-name=sensorllm-icml
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --constraint=a100-80gb
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=18:00:00
#SBATCH --output=results/logs/slurm_%j.out
#SBATCH --error=results/logs/slurm_%j.err

set -euo pipefail
source .venv/bin/activate

export HF_HOME="${SCRATCH:-$HOME}/.cache/huggingface"
export TOKENIZERS_PARALLELISM=false

bash scripts/gpu/launch_a100_full.sh
