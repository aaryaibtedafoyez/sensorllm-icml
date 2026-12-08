# SensorLLM-ICML (`arXiv:2410.10624`) — SensorLLM++ Experimental Suite

An ICML-grade, reproducible experimental framework extending **SensorLLM: Aligning Large Language Models with Motion Sensors for Human Activity Recognition** (Li et al., 2024).

## Proposed ICML Novelty: **SensorLLM++**
SensorLLM encodes sensor channels independently and concatenates them with boundary tokens (`O(C * L)` tokens), relying solely on generative Stage-1 trend QA. **SensorLLM++** introduces three controlled, ablatable improvements:
1. **Dual-Domain (Temporal + rFFT Spectral) Channel Encoder**: Fuses temporal patch features with log-magnitude & cosine-phase spectral embeddings via a learnable gate.
2. **Cross-Channel Perceiver Resampler**: Compresses `C * P` channel tokens into `M` fixed latent motion tokens (`M = 16` pilot / `32` full), capturing inter-axis physical coupling, cutting LLM token length by **5.6×** on UCI-HAR (`90 -> 16`), and masking dead/missing channels cleanly.
3. **Contrastive + Generative Stage-1 Alignment (`L_LM + λ L_InfoNCE`) + Channel-Dropout Regularization**: Tightens sensor-text geometry before Stage-2 tuning and builds test-time resilience to sensor failure, noise, and downsampling.

## Compute Guide: Local Mac (MPS) vs. CUDA GPU

| Stage | Hardware Needed | Approx. Time | Command |
| :--- | :--- | :--- | :--- |
| **Pilot Verification** (UCI-HAR, 3 seeds, all baselines + 5 ablations + robustness + few-shot) | **Apple M5 (16 GB MPS)** — runs locally! | ~3–5 min | `python scripts/run_icml_suite.py --config configs/pilot_mps.yaml` |
| **Full ICML 3B Runs** (LLaMA-3.2-3B + Chronos-Small, 5 seeds, 2–4 datasets) | **1× A10G / RTX 4090 / A100 (24–40 GB VRAM)** | ~4–6 hrs | `bash scripts/gpu/launch_a100_full.sh` |
| **Full ICML 8B Runs** (LLaMA-3-8B + Chronos-Base, 5 seeds, 4 datasets + LOSO) | **1× A100 80GB or H100 80GB** | ~12–18 hrs | `sbatch scripts/gpu/slurm_icml.sbatch` |

## Quickstart
```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -e .
python scripts/run_icml_suite.py --config configs/pilot_mps.yaml --dataset uci_har
python scripts/generate_icml_artifacts.py --results results/logs/pilot_mps_results.json
```
