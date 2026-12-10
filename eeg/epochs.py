"""Epoch extraction and baseline correction."""

from __future__ import annotations

import numpy as np


def baseline_correct(epochs, sfreq, tmin, baseline=(None, 0.0)):
    """Subtract the mean of a ``[b0, b1)`` window from each epoch in place."""
    if baseline is None:
        return epochs
    epochs = np.asarray(epochs, dtype=float)
    times = tmin + np.arange(epochs.shape[-1]) / float(sfreq)
    b0 = times.min() if baseline[0] is None else baseline[0]
    b1 = times.min() if baseline[1] is None else baseline[1]
    mask = (times >= b0) & (times < b1)
    if not mask.any():
        return epochs
    return epochs - epochs[..., mask].mean(axis=-1, keepdims=True)


def extract_epochs(
    x,
    sfreq,
    onsets,
    tmin=-0.2,
    tmax=0.8,
    baseline=(None, 0.0),
):
    """Cut epochs around stimulus onsets.

    Parameters
    ----------
    x : ndarray, shape (n_channels, n_samples)
    sfreq : float
    onsets : array-like of int
        Stimulus onset sample indices into ``x``.
    tmin, tmax : float
        Epoch window in seconds relative to onset.
    baseline : tuple or None
        Baseline window for correction, in seconds.

    Returns
    -------
    epochs : ndarray, shape (n_valid, n_channels, n_times)
    valid : ndarray of bool, shape (n_onsets,)
        Mask of onsets that had a complete epoch inside the recording.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 2:
        raise ValueError(f"x must be 2-D (n_channels, n_samples), got {x.shape}")
    onsets = np.asarray(onsets, dtype=int)
    n_samples = x.shape[1]
    i0 = int(round(tmin * sfreq))
    i1 = int(round(tmax * sfreq))
    length = i1 - i0
    if length <= 0:
        raise ValueError("tmax must be greater than tmin")

    start = onsets + i0
    stop = onsets + i1
    valid = (start >= 0) & (stop <= n_samples)

    epochs = np.empty((int(valid.sum()), x.shape[0], length), dtype=float)
    for k, (s, e) in enumerate(zip(start[valid], stop[valid], strict=False)):
        epochs[k] = x[:, s:e]

    if len(epochs) and baseline is not None:
        epochs = baseline_correct(epochs, sfreq, tmin, baseline)
    return epochs, valid
