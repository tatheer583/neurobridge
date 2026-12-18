"""BCI evaluation metrics, speller helpers, and subject-level statistical tests."""

from __future__ import annotations

import numpy as np

from models.evaluation.metrics import (
    compute_classification_metrics,
    dal_seno_utility,
    paired_wilcoxon_report,
    wolpaw_itr,
)
from paradigms.p300.speller import decode_from_code_scores, score_vector_for_char


def single_trial_auc(y, scores):
    """ROC-AUC for target vs. non-target single-trial detection."""
    from sklearn.metrics import roc_auc_score

    y, scores = np.asarray(y), np.asarray(scores, dtype=float)
    if y.ndim != 1 or not len(y) or scores.shape != y.shape or not np.isfinite(scores).all():
        raise ValueError("Expected matched vectors of labels and finite scores")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Expected binary targets")
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, scores))


def decode_characters(scores, codes, char_ids, reps, max_rep=None):
    """Decode one character per ``char_id`` using the first ``max_rep`` reps."""
    scores = np.asarray(scores, dtype=float)
    codes = np.asarray(codes, dtype=int)
    char_ids = np.asarray(char_ids, dtype=int)
    reps = np.asarray(reps, dtype=int)

    preds = {}
    for cid in np.unique(char_ids):
        mask = char_ids == cid
        if max_rep is not None:
            mask = mask & (reps < max_rep)
        vec = score_vector_for_char(scores, codes, mask)
        preds[int(cid)] = decode_from_code_scores(vec)
    return preds


def character_accuracy(preds, true_chars):
    """Fraction of decoded characters that match ground truth."""
    if not preds:
        return float("nan")
    correct = sum(1 for cid, ch in preds.items() if ch == true_chars[cid])
    return correct / len(preds)


def accuracy_vs_repetitions(scores, codes, char_ids, reps, true_chars, n_reps):
    """Character accuracy as a function of the number of repetitions."""
    return {
        r: character_accuracy(
            decode_characters(scores, codes, char_ids, reps, max_rep=r),
            true_chars,
        )
        for r in range(1, int(n_reps) + 1)
    }


def information_transfer_rate(accuracy, n_classes=36, seconds_per_selection=1.0):
    """ITR in bits per minute (Wolpaw et al. standard formula)."""
    p = float(np.clip(accuracy, 1e-9, 1.0 - 1e-9))
    if n_classes <= 1 or seconds_per_selection <= 0:
        return 0.0
    bits = np.log2(n_classes) + p * np.log2(p) + (1.0 - p) * np.log2((1.0 - p) / (n_classes - 1))
    return float(max(bits, 0.0) * 60.0 / seconds_per_selection)


__all__ = [
    "accuracy_vs_repetitions",
    "character_accuracy",
    "compute_classification_metrics",
    "dal_seno_utility",
    "decode_characters",
    "information_transfer_rate",
    "paired_wilcoxon_report",
    "single_trial_auc",
    "wolpaw_itr",
]
