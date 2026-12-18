"""EEG signal layer: acquisition, preprocessing, epoching, data connectors, visualization."""

from importlib import import_module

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


def __getattr__(name: str):
    """Keep the public EEG API without loading SciPy for the manual workspace CLI."""
    if name not in __all__:
        raise AttributeError(name)
    if name in {"baseline_correct", "extract_epochs"}:
        module = "epochs"
    elif name in {"CH_NAMES", "DEFAULT_SFREQ", "make_recording"}:
        module = "synthetic"
    else:
        module = "preprocessing"
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value
