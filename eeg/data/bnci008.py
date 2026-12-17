"""Native BNCI 2014-008 reader for chronological position replay."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from eeg.preprocessing.causal import CausalBandpassFilter


def cohort_files(root: Path) -> list[Path]:
    folders = {p.parent for p in root.rglob("008-2014/A01.mat")}
    if len(folders) != 1:
        raise ValueError("Expected one 008-2014 directory with A01.mat under the data root")
    folder = folders.pop()
    paths = [folder / f"A{i:02}.mat" for i in range(1, 9)]
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise ValueError(f"Incomplete cohort, missing {missing}")
    return paths


def pulse_starts(signal: np.ndarray) -> np.ndarray:
    x = np.asarray(signal)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all() or not np.isin(x, np.arange(13)).all():
        raise ValueError("Expected a vector of flash codes 0..12")
    if np.any((x[:-1] != 0) & (x[1:] != 0) & (x[:-1] != x[1:])):
        raise ValueError("Adjacent pulses must have a zero gap")
    return np.flatnonzero((x > 0) & np.r_[True, x[:-1] == 0])


def ordered_events(stim, trial):
    starts = pulse_starts(stim)
    if starts.size != 35 * 10 * 12 or not np.array_equal(starts[::120] + 1, trial):
        raise ValueError("Expected 35 aligned character starts and ten sequences each")
    codes = np.asarray(stim)[starts].reshape(35, 10, 12)
    if not np.all(np.sort(codes, axis=-1) == np.arange(1, 13)):
        raise ValueError("Every sequence must contain all twelve codes exactly once")
    if not np.all(np.diff(starts.reshape(35, 120), axis=1) == 64):
        raise ValueError("Unexpected intra-trial spacing at 256 Hz")
    return starts, codes.astype(int) - 1


def target_positions(codes, labels):
    """Recover one zero-based cell per selection using labels only for scoring."""
    if codes.shape != labels.shape or not np.isin(labels, [1, 2]).all():
        raise ValueError("Missing or invalid target markers")
    ordered = np.take_along_axis(labels, codes.argsort(axis=-1), axis=-1)
    mask = (ordered == 2).reshape(len(codes), -1, 2, 6)
    if not np.all(mask.sum(axis=-1) == 1) or not np.all(mask == mask[:, :1]):
        raise ValueError("Target row and column must remain constant inside a selection")
    row, col = mask[:, 0].argmax(axis=-1).T
    return row * 6 + col


def flash_features(signal, starts):
    """Sixteen consecutive 46.875 ms bins per channel, without resampling."""
    x = np.asarray(signal)
    if x.ndim != 2 or x.shape[1] != 8 or not np.isfinite(x).all() or starts[-1] + 192 > len(x):
        raise ValueError("Invalid or truncated eight-channel recording")
    filt = CausalBandpassFilter(256, 0.5, 20, 8)
    filtered = filt.process(x.T).T
    epochs = filtered[starts[:, None] + np.arange(192)]
    return epochs.reshape(len(starts), 16, 12, 8).mean(axis=2).reshape(len(starts), 128)


@dataclass(frozen=True)
class Recording:
    features: np.ndarray
    targets: np.ndarray
    codes: np.ndarray
    truth: np.ndarray


def read_recording(path: Path) -> Recording:
    raw = loadmat(path, simplify_cells=True)["data"]
    if list(raw["channels"]) != "Fz Cz Pz Oz P3 P4 PO7 PO8".split():
        raise ValueError("Unexpected EEG channel order")
    names = [f"{group}{i}" for group in ("Row", "Col") for i in range(1, 7)]
    if list(raw["classes_stim"]) != names or list(raw["classes"]) != ["NonTarget", "Target"]:
        raise ValueError("Unexpected BNCI label order")
    stim = raw["y_stim"]
    y = raw["y"]
    if len(stim) != len(raw["X"]) or y.shape != stim.shape or not np.array_equal(stim != 0, y != 0):
        raise ValueError("Misaligned EEG and markers")
    starts, codes = ordered_events(stim, raw["trial"])
    labels = y[starts]
    truth = target_positions(codes, labels.reshape(codes.shape))
    return Recording(flash_features(raw["X"], starts), (labels == 2).astype(int), codes, truth)
