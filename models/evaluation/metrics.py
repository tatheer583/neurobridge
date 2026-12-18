"""Publication-grade BCI evaluation and statistical testing metrics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import rankdata, wilcoxon
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, roc_auc_score

from models.calibration import (
    _probabilities,
    _validated,
    brier_score,
    expected_calibration_error,
    negative_log_likelihood,
)


def wolpaw_itr(n_classes: int, accuracy: float, trial_duration_s: float) -> float:
    """Classic Wolpaw Information Transfer Rate in bits/minute (Wolpaw et al., 2002)."""
    if n_classes < 2 or trial_duration_s <= 0.0:
        return 0.0
    p = float(np.clip(accuracy, 1e-6, 1.0 - 1e-6))
    if p <= 1.0 / n_classes:
        return 0.0
    if accuracy >= 1.0:
        bits_per_trial = math.log2(n_classes)
    else:
        bits_per_trial = (
            math.log2(n_classes) + p * math.log2(p) + (1.0 - p) * math.log2((1.0 - p) / (n_classes - 1))
        )
    return float(max(0.0, bits_per_trial) * (60.0 / trial_duration_s))


def dal_seno_utility(n_classes: int, accuracy: float, trial_duration_s: float) -> float:
    """Dal Seno BCI Utility metric in bits/minute (Dal Seno et al., 2010, IEEE TNSRE).

    Explicitly penalizes errors by accounting for BACKSPACE correction cycles;
    collapses cleanly to 0 bits/min whenever accuracy <= 0.50.
    """
    if n_classes < 2 or trial_duration_s <= 0.0 or accuracy <= 0.5:
        return 0.0
    p = float(np.clip(accuracy, 0.5, 1.0))
    bits_per_symbol = math.log2(n_classes - 1) if n_classes > 2 else 1.0
    expected_net_symbols = 2.0 * p - 1.0
    return float(max(0.0, expected_net_symbols * bits_per_symbol * (60.0 / trial_duration_s)))


def compute_classification_metrics(
    y_true: np.ndarray,
    logits: np.ndarray,
    probs: np.ndarray | None = None,
) -> dict[str, float | str | None]:
    """Compute metrics, recording absent classes separately from measured scores."""
    from scipy.special import softmax

    logits, y_true = _validated(logits, y_true)
    if probs is None:
        probs = softmax(logits, axis=-1)
    else:
        probs, _ = _probabilities(probs, y_true)
        if probs.shape != logits.shape:
            raise ValueError("Probability and logit shapes must match")
    y_pred = np.argmax(probs, axis=1)
    n_classes = probs.shape[1]
    present = len(np.unique(y_true))
    acc = float(np.mean(y_pred == y_true))
    bal_acc = acc if present == 1 else float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    kappa = None if present == 1 else float(cohen_kappa_score(y_true, y_pred))
    if present < n_classes:
        roc_auc = None
    elif n_classes == 2:
        roc_auc = float(roc_auc_score(y_true, probs[:, 1]))
    else:
        roc_auc = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))

    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "roc_auc": roc_auc,
        "roc_auc_reason": "missing_classes" if roc_auc is None else None,
        "macro_f1": macro_f1,
        "kappa": kappa,
        "ece": expected_calibration_error(probs, y_true),
        "brier": brier_score(probs, y_true),
        "nll": negative_log_likelihood(logits, y_true),
    }


def paired_wilcoxon_report(
    scores_a: np.ndarray | list[float],
    scores_b: np.ndarray | list[float],
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Subject-level paired two-sided Wilcoxon test + rank-biserial r + 95% bootstrap CI."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.ndim != 1 or a.shape != b.shape or not len(a) or not np.isfinite([a, b]).all():
        raise ValueError("Expected matched finite vectors")
    if n_bootstrap < 1:
        raise ValueError("Expected positive bootstrap count")
    diff = b - a
    n = len(diff)

    if n < 2 or np.all(diff == 0.0):
        return {
            "n_subjects": n,
            "mean_a": float(np.mean(a)) if n else 0.0,
            "mean_b": float(np.mean(b)) if n else 0.0,
            "mean_delta": float(np.mean(diff)) if n else 0.0,
            "ci95_low": float(diff.mean()),
            "ci95_high": float(diff.mean()),
            "p_value": 1.0,
            "rank_biserial_r": 0.0,
        }

    _, p_val = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
    nonzero = diff[diff != 0.0]
    ranks = rankdata(np.abs(nonzero))
    rank_biserial = float(np.dot(np.sign(nonzero), ranks) / ranks.sum())

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    boot_means = np.mean(diff[idx], axis=1)
    ci_low, ci_high = np.quantile(boot_means, [0.025, 0.975])

    return {
        "n_subjects": n,
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_delta": float(np.mean(diff)),
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "p_value": float(p_val),
        "rank_biserial_r": float(rank_biserial),
    }
