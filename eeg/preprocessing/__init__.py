"""Signal preprocessing filters (offline helpers + strictly causal online submodule).

Offline zero-phase helpers are preserved for backward compatibility with the
synthetic P300 baseline (`tests/test_pipeline.py`); live/online streaming code
uses ``eeg.preprocessing.causal`` (`CausalBandpassFilter`, `OnlineEuclideanAligner`).
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy import signal

from eeg.preprocessing.causal import CausalBandpassFilter, OnlineEuclideanAligner


def bandpass_filter(x, sfreq, l_freq=0.1, h_freq=20.0, order=4, axis=-1):
    """Zero-phase Butterworth band-pass (or low-pass if ``l_freq <= 0``)."""
    x = np.asarray(x, dtype=float)
    nyq = 0.5 * float(sfreq)
    high = min(float(h_freq), 0.99 * nyq)
    low = max(float(l_freq), 0.0)
    if low <= 0.0:
        b, a = signal.butter(order, high / nyq, btype="lowpass")
    else:
        if low >= high:
            raise ValueError(f"l_freq ({l_freq}) must be < h_freq ({h_freq})")
        b, a = signal.butter(order, [low / nyq, high / nyq], btype="bandpass")
    return signal.filtfilt(b, a, x, axis=axis)


def notch_filter(x, sfreq, freq=50.0, q=30.0, axis=-1):
    """Remove line noise at ``freq`` Hz with an IIR notch."""
    x = np.asarray(x, dtype=float)
    nyq = 0.5 * float(sfreq)
    if freq >= nyq:
        return x
    b, a = signal.iirnotch(freq / nyq, q)
    return signal.filtfilt(b, a, x, axis=axis)


def resample(x, sfreq, target_sfreq, axis=-1):
    """Polyphase resampling. Returns ``(resampled, target_sfreq)``."""
    x = np.asarray(x, dtype=float)
    if target_sfreq is None or abs(float(sfreq) - float(target_sfreq)) < 1e-9:
        return x, float(sfreq)
    frac = Fraction(float(target_sfreq) / float(sfreq)).limit_denominator(1000)
    y = signal.resample_poly(x, frac.numerator, frac.denominator, axis=axis)
    return y, float(target_sfreq)


def standardize(x, axis=-1, eps=1e-8):
    """Zero-mean unit-variance along ``axis``."""
    x = np.asarray(x, dtype=float)
    mean = x.mean(axis=axis, keepdims=True)
    std = x.std(axis=axis, keepdims=True)
    return (x - mean) / (std + eps)


def preprocess_recording(
    x,
    sfreq,
    l_freq=0.1,
    h_freq=20.0,
    notch=None,
    target_sfreq=None,
    order=4,
):
    """Full continuous-signal offline preprocessing chain."""
    x = np.asarray(x, dtype=float)
    if notch is not None:
        x = notch_filter(x, sfreq, freq=notch)
    x = bandpass_filter(x, sfreq, l_freq=l_freq, h_freq=h_freq, order=order)
    x, sfreq = resample(x, sfreq, target_sfreq)
    return x, sfreq


__all__ = [
    "CausalBandpassFilter",
    "OnlineEuclideanAligner",
    "bandpass_filter",
    "notch_filter",
    "preprocess_recording",
    "resample",
    "standardize",
]
