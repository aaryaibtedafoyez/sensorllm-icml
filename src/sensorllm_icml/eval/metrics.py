"""ICML-grade evaluation metrics & statistical significance tests.

Includes:
  - Macro-F1, Accuracy, Expected Calibration Error (ECE)
  - Non-parametric Bootstrap 95% Confidence Intervals
  - Paired Wilcoxon signed-rank / t-test across seeds + McNemar test on test predictions
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    confidences = np.max(y_prob, axis=-1)
    predictions = np.argmax(y_prob, axis=-1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (confidences > bin_edges[i]) & (confidences <= bin_edges[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(np.mean(accuracies[mask]) - np.mean(confidences[mask]))
    return float(ece)


def compute_classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray
) -> Dict[str, float]:
    return {
        "f1_macro": float(f1_score(y_true, y_pred, average="macro") * 100.0),
        "accuracy": float(accuracy_score(y_true, y_pred) * 100.0),
        "ece": float(expected_calibration_error(y_true, y_prob) * 100.0),
    }


def bootstrap_ci(values: List[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 42) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) <= 1:
        return float(arr[0]), float(arr[0])
    rng = np.random.default_rng(seed)
    means = [float(np.mean(rng.choice(arr, size=len(arr), replace=True))) for _ in range(n_boot)]
    lo = float(np.percentile(means, 100 * (alpha / 2.0)))
    hi = float(np.percentile(means, 100 * (1.0 - alpha / 2.0)))
    return lo, hi


def paired_significance_test(
    scores_a: List[float],
    scores_b: List[float],
    y_true: List[int] | None = None,
    pred_a: List[int] | None = None,
    pred_b: List[int] | None = None,
) -> Dict[str, float]:
    """Compare method A (SensorLLM++) vs method B (SensorLLM-Base) via paired t-test and McNemar test."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    diff = a - b
    mean_gain = float(np.mean(diff))

    if len(a) >= 2 and np.std(diff) > 1e-12:
        _, t_p = stats.ttest_rel(a, b)
        p_paired = float(t_p)
    else:
        p_paired = 1.0

    p_mcnemar = 1.0
    if y_true is not None and pred_a is not None and pred_b is not None:
        yt = np.asarray(y_true)
        ca = np.asarray(pred_a) == yt
        cb = np.asarray(pred_b) == yt
        n10 = int(np.sum(ca & ~cb))  # A right, B wrong
        n01 = int(np.sum(~ca & cb))  # A wrong, B right
        if (n10 + n01) > 0:
            p_mcnemar = float(stats.binomtest(min(n10, n01), n10 + n01, 0.5).pvalue)

    return {
        "mean_gain_f1": mean_gain,
        "p_value_paired_t": p_paired,
        "p_value_mcnemar": p_mcnemar,
    }
