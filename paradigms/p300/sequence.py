"""Stimulus sequence generation for the row/column P300 speller."""

from __future__ import annotations

import numpy as np

N_CODES = 12


def make_sequence(n_reps=15, rng=None):
    """Return a block-randomized row/column stimulus sequence.

    Each repetition is a random permutation of the 12 codes (1..12), so every
    row and column is intensified exactly once per repetition.

    Returns
    -------
    codes : ndarray
        Length ``n_reps * 12`` of stimulus codes.
    reps : ndarray
        Repetition index for each stimulus.
    """
    rng = np.random.default_rng() if rng is None else rng
    base = np.arange(1, N_CODES + 1)
    blocks = [rng.permutation(base) for _ in range(int(n_reps))]
    codes = np.concatenate(blocks).astype(int)
    reps = np.repeat(np.arange(int(n_reps)), N_CODES).astype(int)
    return codes, reps
