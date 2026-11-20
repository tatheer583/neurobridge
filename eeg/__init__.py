"""EEG signal layer: acquisition, preprocessing, epoching, visualization."""

from .preprocessing import (
    bandpass_filter,
    notch_filter,
    resample,
    standardize,
    preprocess_recording,
)
from .epochs import extract_epochs, baseline_correct
from .synthetic import make_recording, CH_NAMES, DEFAULT_SFREQ

__all__ = [
    "bandpass_filter",
    "notch_filter",
    "resample",
    "standardize",
    "preprocess_recording",
    "extract_epochs",
    "baseline_correct",
    "make_recording",
    "CH_NAMES",
    "DEFAULT_SFREQ",
]
