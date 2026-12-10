"""EEG signal layer: acquisition, preprocessing, epoching, data connectors, visualization."""

from .epochs import baseline_correct, extract_epochs
from .preprocessing import (
    CausalBandpassFilter,
    OnlineEuclideanAligner,
    bandpass_filter,
    notch_filter,
    preprocess_recording,
    resample,
    standardize,
)
from .synthetic import CH_NAMES, DEFAULT_SFREQ, make_recording

__all__ = [
    "CH_NAMES",
    "DEFAULT_SFREQ",
    "CausalBandpassFilter",
    "OnlineEuclideanAligner",
    "bandpass_filter",
    "baseline_correct",
    "extract_epochs",
    "make_recording",
    "notch_filter",
    "preprocess_recording",
    "resample",
    "standardize",
]
