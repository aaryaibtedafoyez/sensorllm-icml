# ICML Research & Execution Plan: SensorLLM++ (`arXiv:2410.10624`)

> [!IMPORTANT]
> **Repository:** [github.com/aaryaibtedafoyez/sensorllm-icml](https://github.com/aaryaibtedafoyez/sensorllm-icml)  
> **1-Click Colab GPU Notebook:** [Open in Google Colab](https://colab.research.google.com/github/aaryaibtedafoyez/sensorllm-icml/blob/main/notebooks/SensorLLM_ICML_GPU.ipynb)

---

## 1. Baseline Paper Overview: SensorLLM (`arXiv:2410.10624`)

**Paper:** *SensorLLM: Aligning Large Language Models with Motion Sensors for Human Activity Recognition* (Li et al., 2024; official repo: `cruiseresearchgroup/SensorLLM`).

### Architecture
- **Time-Series Backbone:** Pretrained **Chronos** encoder processing raw sensor segments.
- **LLM Backbone:** Causal LLM (**LLaMA-3-8B** / **LLaMA-3.2-3B**).
- **Stage 1 (Sensor–Language Alignment / SensorQA):** Automatically generates label-free textual trend descriptions for single-channel segments and wraps channels with boundary tokens (`<ch_start> ... <ch_end>`).
- **Stage 2 (Task-Aware Tuning):** Adapts the aligned model for multi-channel downstream Human Activity Recognition (HAR) classification.

### Published Benchmark Reference (F1-Macro %)

| Model / Baseline | USC-HAD | UCI-HAR | PAMAP2 | MHealth | CAPTURE-24 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| PatchTST | 49.6 | 85.4 | 77.0 | 75.2 | 32.8 |
| iTransformer | 48.4 | 81.8 | 76.6 | 80.4 | 19.8 |
| TimesNet | 52.2 | 87.4 | 76.2 | 78.4 | 34.8 |
| DeepConvLSTM | 48.8 | 89.2 | 78.4 | 75.0 | 40.4 |
| Attend (Abedin et al.) | 60.2 | **93.2** | 84.6 | 83.4 | 43.6 |
| GPT4TS | 54.2 | 88.2 | 80.4 | 76.4 | 32.8 |
| Chronos + MLP | 44.2 | 82.2 | 79.8 | 83.0 | 38.0 |
| SensorLLM-3B | 60.4 | 90.8 | — | 88.4 | — |
| **SensorLLM-8B** | **61.2 ± 3.56** | 91.2 ± 1.48 | **86.2 ± 1.48** | **89.4 ± 3.85** | **48.6** |

---

## 2. Key Gaps & Proposed ICML Novelty: **SensorLLM++**

To go beyond reproduction and build an ICML-caliber contribution, **SensorLLM++** targets three structural limitations of SensorLLM:

| SensorLLM Limitation | SensorLLM++ Component | Expected Impact |
| :--- | :--- | :--- |
| **1. $O(C \cdot L)$ token explosion & weak cross-axis fusion** (channels encoded independently and concatenated) | **Cross-Channel Perceiver Resampler** (Q-Former style cross-attention compressing $C \cdot P$ tokens into $M$ fixed latent motion tokens, with dead-channel key masking) | **5.6× token reduction** on UCI-HAR (`90 -> 16`), explicit 3-axis acc/gyro coupling, graceful handling of missing channels |
| **2. Purely temporal tokenization** misses periodic gait/harmonic structure | **Dual-Domain (Temporal + rFFT Spectral) Channel Encoder** (gated fusion of temporal patch embeddings + normalized log-magnitude & cosine-phase rFFT features) | Stronger separation of periodic activities (walking, stairs, jogging, cycling) & better resilience to sampling-rate shifts |
| **3. Generative-only Stage-1 alignment** leaves loose sensor-text geometry and brittle test-time robustness | **Dual Alignment Loss ($\mathcal{L}_{\text{LM}} + \lambda \mathcal{L}_{\text{InfoNCE}}$) + Structured Channel-Dropout Regularization** | Tighter sensor-language alignment, higher few-shot label efficiency, and strong robustness under missing sensors & noise |

```mermaid
flowchart LR
    X["Raw Multi-Channel IMU (B, C, T)"] --> E["Dual-Domain Encoder (Temporal + rFFT)"]
    E --> CD["Channel-ID + Channel-Dropout Masking"]
    CD --> R["Cross-Channel Perceiver Resampler (M Latents)"]
    R --> LLM["LLM Backbone (LLaMA-3-8B / LoRA)"]
    R --> C["Stage-1 InfoNCE Contrastive Alignment"]
    LLM --> QA["Stage-1 Generative SensorQA Loss"]
    LLM --> CLS["Stage-2 Attention-Pooled HAR Classifier"]
```

---

## 3. ICML Experimental & Evaluation Protocol

All experiments are implemented in the repository with strict subject-disjoint splits (no subject leakage between train, validation, and test):

1. **Main Benchmark Comparison (Multi-Seed):**
   - Baselines: `DeepConvLSTM`, `PatchTST`, `SensorLLM-Base`, **`SensorLLM++ (Ours)`**.
   - Metrics: **Macro-F1 (%)**, **Accuracy (%)**, **Expected Calibration Error (ECE %)**, **LLM Input Tokens**, and **Inference Latency (ms/sample)**.
   - Statistical Rigor: Mean ± std across **5 seeds** (`[42, 123, 456, 789, 2026]`), **95% non-parametric bootstrap CI**, **paired t-test**, and **McNemar's test** on test predictions.
2. **Controlled Ablation Study (5 Variants):**
   - `Abl_no_Spectral` (remove rFFT branch)
   - `Abl_no_Resampler` (revert to $O(C \cdot P)$ channel-boundary concatenation)
   - `Abl_no_Contrastive` (remove Stage-1 InfoNCE loss)
   - `Abl_no_Stage1` (skip Stage-1 alignment entirely)
   - `Abl_no_ChDrop` (disable structured channel-dropout regularization)
3. **Robustness Stress Tests:**
   - **Missing Sensor Channels:** Random channel zeroing at test time (`0%, 20%, 40%, 60%`).
   - **Additive Sensor Noise:** Gaussian noise $\sigma \in \{0.0, 0.1, 0.25, 0.5\}$.
   - **Sampling-Rate Shift:** Downsampling `1x (50Hz) -> 2x (25Hz) -> 4x (12.5Hz)`.
4. **Few-Shot Label-Efficiency Curves:**
   - Stage-1 uses 100% unlabeled sensor windows; Stage-2 trains on stratified labeled subsets (`1%, 5%, 10%, 25%, 50%, 100%`).
5. **Publication-Ready Artifacts (Auto-Generated):**
   - `table1_main_benchmark.tex` & `table2_ablations.tex` (`booktabs` format, bold best / underline second-best).
   - `fig1_robustness.pdf` (3-panel degradation curves) & `fig2_fewshot_and_ablations.pdf`.

---

## 4. GPU & Compute Roadmap (No Local GPU Required)

Your Mac (Apple M5, 16 GB unified memory) has no CUDA GPU, so run experiments in the cloud using one of these tiers:

| Tier | Platform | Hardware | Cost | Best For | Est. Runtime |
| :--- | :--- | :--- | :---: | :--- | :---: |
| **1. Free (Fastest)** | **Google Colab** | 1× NVIDIA T4 (16 GB) | **Free** | Full UCI-HAR multi-seed benchmark + 5 ablations + robustness + few-shot + LaTeX tables & PDFs | ~3–5 min |
| **2. Free (Longer)** | **Kaggle Notebooks** | P100 or 2× T4 (30 hrs/wk) | **Free** | Multi-dataset runs (UCI-HAR + USC-HAD + MHealth + PAMAP2) without Colab disconnects | 1–4 hrs |
| **3. Free Credits** | **Lightning AI Studios** | T4 / L4 / A10G (24 GB) | **Free monthly credits** | `Llama-3.2-3B-Instruct` + LoRA + Chronos-Small runs | ~4–6 hrs |
| **4. Paper-Scale** | **RunPod / Vast.ai / Colab Pro+ / Slurm** | 1× A100 80GB or H100 80GB | ~\$1.30–\$1.80/hr (~\$15–\$25 total) | Full 5-seed **LLaMA-3-8B + Chronos-Base** across all 4 HAR datasets + LOSO | ~12–18 hrs |

### Exact Commands on Any Cloud GPU

#### Option A: Google Colab (1-Click)
1. Open: `https://colab.research.google.com/github/aaryaibtedafoyez/sensorllm-icml/blob/main/notebooks/SensorLLM_ICML_GPU.ipynb`
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Click **Runtime → Run all**.

#### Option B: Full Paper-Scale A100 / H100 Run
```bash
git clone https://github.com/aaryaibtedafoyez/sensorllm-icml.git
cd sensorllm-icml
export HF_TOKEN="hf_your_token_here"   # Required for Meta-Llama-3-8B-Instruct
bash scripts/gpu/launch_a100_full.sh   # Or: sbatch scripts/gpu/slurm_icml.sbatch
```

---

## 5. Repository Structure (`aaryaibtedafoyez/sensorllm-icml`)

- `configs/pilot_mps.yaml` — Fast 3-seed UCI-HAR benchmark, ablations, robustness & few-shot config (runs in ~3–5 min on Colab T4).
- `configs/icml_full.yaml` — Full 5-seed LLaMA-3-8B + Chronos BF16/LoRA config across UCI-HAR, USC-HAD, MHealth, and PAMAP2.
- `src/sensorllm_icml/data/` — Subject-disjoint HAR dataset loaders, automatic UCI-HAR downloader, Stage-1 SensorQA generator, and corruption utilities.
- `src/sensorllm_icml/models/` — `DeepConvLSTM`, `PatchTST`, `SensorLLM-Base`, `SensorLLM++`, all 5 ablations, and `FullGPUSensorLLM` (HuggingFace LLaMA + PEFT LoRA).
- `src/sensorllm_icml/training/` — Two-stage trainer with differential LRs, cosine schedule, best-val checkpointing, and latency/token profiling.
- `src/sensorllm_icml/eval/` — Macro-F1, Accuracy, ECE, bootstrap 95% CIs, paired t-test, and McNemar test.
- `scripts/run_icml_suite.py` & `scripts/generate_icml_artifacts.py` — End-to-end experiment runner and LaTeX/PDF artifact generator.
- `notebooks/SensorLLM_ICML_GPU.ipynb` — Ready-to-run Colab/Kaggle GPU notebook.
- `scripts/gpu/launch_a100_full.sh` & `scripts/gpu/slurm_icml.sbatch` — Cloud & HPC Slurm launch scripts.

---

## 6. GitHub Setup Status

- **GitHub CLI (`gh 2.106.1`)** is installed at `/Users/macbook/.local/bin/gh` and authenticated as **`aaryaibtedafoyez`**.
- All code is pushed to **`https://github.com/aaryaibtedafoyez/sensorllm-icml`**.
- Local temporary copy on your Mac has been deleted as requested.
