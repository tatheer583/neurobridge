"""Offline evaluation on complete recorded sequences, independent of text priors."""

import numpy as np
from scipy.special import softmax


def folds(n: int):
    if n < 3:
        raise ValueError("At least three people required")
    for test in range(n):
        val = (test + 1) % n
        yield [i for i in range(n) if i not in (test, val)], val, test


def posteriors(codes, log_odds):
    """One row plus one column per cell cancels a shared log-prior offset."""
    codes = np.asarray(codes)
    scores = np.asarray(log_odds, dtype=float)
    if codes.ndim != 3 or codes.shape[-1] != 12 or not np.all(np.sort(codes, axis=-1) == np.arange(12)):
        raise ValueError("Expected complete row-first flash permutations")
    if scores.size != codes.size or not np.isfinite(scores).all():
        raise ValueError("Expected one finite score per stimulus")
    ordered = np.take_along_axis(scores.reshape(codes.shape), codes.argsort(axis=-1), axis=-1)
    sums = np.cumsum(ordered, axis=1)
    cells = sums[:, :, :6, None] + sums[:, :, None, 6:]
    return softmax(cells.reshape(*codes.shape[:2], 36), axis=-1)
