#!/usr/bin/env python3
"""Generate ICML-Ready LaTeX Tables and Publication-Quality Vector Figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sensorllm_icml.eval.metrics import bootstrap_ci, paired_significance_test


plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def summarize_runs(runs: List[Dict[str, object]]) -> Dict[str, float]:
    f1s = [float(r["test_f1_macro"]) for r in runs]
    accs = [float(r["test_accuracy"]) for r in runs]
    eces = [float(r["test_ece"]) for r in runs]
    lats = [float(r["latency_ms_per_sample"]) for r in runs]
    ci_lo, ci_hi = bootstrap_ci(f1s)
    return {
        "f1_mean": float(np.mean(f1s)),
        "f1_std": float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0,
        "f1_ci_lo": ci_lo,
        "f1_ci_hi": ci_hi,
        "acc_mean": float(np.mean(accs)),
        "acc_std": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
        "ece_mean": float(np.mean(eces)),
        "lat_ms": float(np.mean(lats)),
        "tokens": int(runs[0]["num_llm_tokens"]),
        "params_k": float(runs[0]["num_params"]) / 1e3,
    }


def generate_latex_tables(data: Dict[str, object], out_dir: Path) -> Dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    main = data["main_benchmark"]
    abls = data.get("ablations", {})

    summaries = {k: summarize_runs(v) for k, v in main.items()}
    # Statistical significance: SensorLLM++ vs SensorLLM-Base
    sig = paired_significance_test(
        [r["test_f1_macro"] for r in main["SensorLLM++"]],
        [r["test_f1_macro"] for r in main["SensorLLM-Base"]],
        y_true=main["SensorLLM++"][0].get("y_true"),
        pred_a=main["SensorLLM++"][0].get("y_pred"),
        pred_b=main["SensorLLM-Base"][0].get("y_pred"),
    )

    # Table 1: Main Benchmark Table (ICML booktabs format)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Main HAR benchmark comparison on UCI-HAR (subject-disjoint split, mean $\pm$ std across "
        + str(len(data["seeds"]))
        + r" seeds). \textbf{Bold} denotes best, \underline{underline} second-best.}",
        r"\label{tab:main_benchmark}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Method & Macro-F1 (\%) $\uparrow$ & Accuracy (\%) $\uparrow$ & ECE (\%) $\downarrow$ & LLM Tokens $\downarrow$ & Latency (ms) $\downarrow$ \\",
        r"\midrule",
    ]
    sorted_f1 = sorted(summaries.items(), key=lambda kv: kv[1]["f1_mean"], reverse=True)
    best_name = sorted_f1[0][0]
    second_name = sorted_f1[1][0] if len(sorted_f1) > 1 else ""

    for name, s in summaries.items():
        f1_str = f"{s['f1_mean']:.2f} $\\pm$ {s['f1_std']:.2f}"
        if name == best_name:
            f1_str = r"\textbf{" + f1_str + "}"
        elif name == second_name:
            f1_str = r"\underline{" + f1_str + "}"
        tok_str = "--" if s["tokens"] == 0 else str(s["tokens"])
        disp = r"\textbf{SensorLLM++ (Ours)}" if name == "SensorLLM++" else name
        lines.append(
            f"{disp} & {f1_str} & {s['acc_mean']:.2f} $\\pm$ {s['acc_std']:.2f} & "
            f"{s['ece_mean']:.2f} & {tok_str} & {s['lat_ms']:.3f} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ]
    (out_dir / "table1_main_benchmark.tex").write_text("\n".join(lines), encoding="utf-8")

    # Table 2: Ablation Study
    if abls:
        full_f1 = summaries["SensorLLM++"]["f1_mean"]
        abl_lines = [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Controlled ablation study of SensorLLM++ components on UCI-HAR.}",
            r"\label{tab:ablations}",
            r"\begin{tabular}{lccc}",
            r"\toprule",
            r"Variant & Macro-F1 (\%) $\uparrow$ & $\Delta$ F1 & LLM Tokens $\downarrow$ \\",
            r"\midrule",
            f"\\textbf{{SensorLLM++ (Full)}} & \\textbf{{{full_f1:.2f} $\\pm$ {summaries['SensorLLM++']['f1_std']:.2f}}} & -- & {summaries['SensorLLM++']['tokens']} \\\\",
            r"\midrule",
        ]
        pretty_map = {
            "Abl_no_Spectral": "w/o Spectral (rFFT) Branch",
            "Abl_no_Resampler": "w/o Cross-Channel Resampler",
            "Abl_no_Contrastive": "w/o Contrastive InfoNCE Loss",
            "Abl_no_Stage1": "w/o Stage-1 Alignment",
            "Abl_no_ChDrop": "w/o Channel-Dropout Reg.",
        }
        for k, runs in abls.items():
            s = summarize_runs(runs)
            delta = s["f1_mean"] - full_f1
            abl_lines.append(
                f"{pretty_map.get(k, k)} & {s['f1_mean']:.2f} $\\pm$ {s['f1_std']:.2f} & "
                f"{delta:+.2f} & {s['tokens']} \\\\"
            )
        abl_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        (out_dir / "table2_ablations.tex").write_text("\n".join(abl_lines), encoding="utf-8")

    return {"summaries": summaries, "significance": sig}


def generate_figures(data: Dict[str, object], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    main = data["main_benchmark"]
    abls = data.get("ablations", {})
    few_shot = data.get("few_shot", {})

    colors = {
        "DeepConvLSTM": "#7f8c8d",
        "PatchTST": "#3498db",
        "SensorLLM-Base": "#e67e22",
        "SensorLLM++": "#1f77b4",
    }

    # Figure 1: 3-Panel Robustness Degradation Curves (Channel Dropout, Noise, Downsampling)
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.3), sharey=False)
    plot_models = [m for m in ["PatchTST", "SensorLLM-Base", "SensorLLM++"] if m in main and "robustness" in main[m][0]]

    # Panel A: Missing Channels
    ax = axes[0]
    for m in plot_models:
        rates = sorted([float(k) for k in main[m][0]["robustness"]["channel_dropout"].keys()])
        means = [np.mean([r["robustness"]["channel_dropout"][str(rt)] for r in main[m]]) for rt in rates]
        stds = [np.std([r["robustness"]["channel_dropout"][str(rt)] for r in main[m]]) for rt in rates]
        ax.errorbar(
            [r * 100 for r in rates], means, yerr=stds, marker="o", linewidth=2, capsize=3,
            label=m, color=colors.get(m, None)
        )
    ax.set_title("(a) Missing Sensor Channels")
    ax.set_xlabel("Dropped Channels (%)")
    ax.set_ylabel("Macro-F1 (%)")
    ax.grid(alpha=0.25, linestyle="--")

    # Panel B: Gaussian Noise
    ax = axes[1]
    for m in plot_models:
        sigs = sorted([float(k) for k in main[m][0]["robustness"]["noise_sigma"].keys()])
        means = [np.mean([r["robustness"]["noise_sigma"][str(sg)] for r in main[m]]) for sg in sigs]
        stds = [np.std([r["robustness"]["noise_sigma"][str(sg)] for r in main[m]]) for sg in sigs]
        ax.errorbar(
            sigs, means, yerr=stds, marker="s", linewidth=2, capsize=3,
            label=m, color=colors.get(m, None)
        )
    ax.set_title("(b) Additive Sensor Noise")
    ax.set_xlabel(r"Noise Std ($\sigma$)")
    ax.grid(alpha=0.25, linestyle="--")

    # Panel C: Downsampling
    ax = axes[2]
    for m in plot_models:
        facs = sorted([int(k) for k in main[m][0]["robustness"]["downsample"].keys()])
        means = [np.mean([r["robustness"]["downsample"][str(fc)] for r in main[m]]) for fc in facs]
        stds = [np.std([r["robustness"]["downsample"][str(fc)] for r in main[m]]) for fc in facs]
        ax.errorbar(
            [f"{50 // fc}Hz" for fc in facs], means, yerr=stds, marker="^", linewidth=2, capsize=3,
            label=m, color=colors.get(m, None)
        )
    ax.set_title("(c) Sampling-Rate Shift")
    ax.set_xlabel("Effective Sampling Rate")
    ax.grid(alpha=0.25, linestyle="--")
    axes[2].legend(frameon=False, loc="lower left")

    fig.tight_layout()
    fig.savefig(out_dir / "fig1_robustness.pdf")
    fig.savefig(out_dir / "fig1_robustness.png")
    plt.close(fig)

    # Figure 2: Few-Shot Label Efficiency + Ablation Bar Chart
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))

    # Left: Few-Shot Curve
    ax = axes[0]
    if few_shot:
        for m, fdict in few_shot.items():
            fracs = sorted([float(k) for k in fdict.keys()])
            xs = [f * 100 for f in fracs] + [100.0]
            means = [np.mean([r["test_f1_macro"] for r in fdict[str(f)]]) for f in fracs]
            means.append(np.mean([r["test_f1_macro"] for r in main[m]]))
            ax.plot(xs, means, marker="o", linewidth=2, label=m, color=colors.get(m, None))
        ax.set_title("(a) Label-Efficiency (Few-Shot HAR)")
        ax.set_xlabel("Labeled Training Data (%)")
        ax.set_ylabel("Macro-F1 (%)")
        ax.grid(alpha=0.25, linestyle="--")
        ax.legend(frameon=False, loc="lower right")

    # Right: Ablation Impact
    ax = axes[1]
    if abls:
        full_s = summarize_runs(main["SensorLLM++"])
        labels = ["Full\nSensorLLM++"]
        vals = [full_s["f1_mean"]]
        errs = [full_s["f1_std"]]
        short_names = {
            "Abl_no_Spectral": "w/o\nSpectral",
            "Abl_no_Resampler": "w/o\nResampler",
            "Abl_no_Contrastive": "w/o\nInfoNCE",
            "Abl_no_Stage1": "w/o\nStage-1",
            "Abl_no_ChDrop": "w/o\nChDrop",
        }
        for k, runs in abls.items():
            s = summarize_runs(runs)
            labels.append(short_names.get(k, k))
            vals.append(s["f1_mean"])
            errs.append(s["f1_std"])
        bar_colors = ["#1f77b4"] + ["#95a5a6"] * len(abls)
        x_pos = np.arange(len(labels))
        ax.bar(x_pos, vals, yerr=errs, capsize=3, color=bar_colors, edgecolor="black", linewidth=0.6)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylim(max(0, min(vals) - 6), min(100, max(vals) + 3))
        ax.set_title("(b) Component Ablation Study")
        ax.set_ylabel("Macro-F1 (%)")
        ax.grid(axis="y", alpha=0.25, linestyle="--")

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_fewshot_and_ablations.pdf")
    fig.savefig(out_dir / "fig2_fewshot_and_ablations.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate ICML LaTeX Tables and Figures")
    parser.add_argument("--results", type=str, default="results/logs/pilot_mps_results.json")
    parser.add_argument("--tables-dir", type=str, default="results/tables")
    parser.add_argument("--figures-dir", type=str, default="results/figures")
    args = parser.parse_args()

    with open(args.results, "r", encoding="utf-8") as f:
        data = json.load(f)

    stats_out = generate_latex_tables(data, Path(args.tables_dir))
    generate_figures(data, Path(args.figures_dir))

    print("\n=== ICML Summary ===")
    for name, s in stats_out["summaries"].items():
        print(
            f"  {name:16s} | F1: {s['f1_mean']:.2f} ± {s['f1_std']:.2f}% "
            f"(95% CI [{s['f1_ci_lo']:.2f}, {s['f1_ci_hi']:.2f}]) | "
            f"Acc: {s['acc_mean']:.2f}% | ECE: {s['ece_mean']:.2f}% | Tokens: {s['tokens']}"
        )
    sig = stats_out["significance"]
    print(
        f"\n  SensorLLM++ vs SensorLLM-Base: ΔF1 = {sig['mean_gain_f1']:+.2f}% | "
        f"paired t-test p = {sig['p_value_paired_t']:.4f} | McNemar p = {sig['p_value_mcnemar']:.4e}"
    )


if __name__ == "__main__":
    main()
