"""Loaders for public P300 speller datasets."""

from __future__ import annotations

import numpy as np


def load_bci_competition_iii(
    path,
    sfreq=240.0,
    tmin=0.0,
    tmax=0.8,
    matrix=None,
):
    """Load a BCI Competition III Data Set II ``.mat`` file (subject A or B).

    Expected variables: ``Signal`` (n_chars, n_samples, n_channels),
    ``Flashing``, ``StimulusCode`` and, for training files, ``StimulusType`` and
    ``TargetChar``. Returns a dict in the canonical NeuroBridge format with
    pre-cut ``epochs`` (n_epochs, n_channels, n_times) plus per-epoch metadata.

    Test files do not contain ``StimulusType``; target labels are then recomputed
    from ``TargetChar`` when available. Without either field, ``target`` is
    None and the recording can only be used for unscored inference.
    """
    from scipy.io import loadmat

    from paradigms.p300.speller import MATRIX

    if matrix is None:
        matrix = MATRIX

    mat = loadmat(str(path))
    if "Signal" not in mat:
        raise ValueError(f"{path} does not look like a BCI Competition III P300 file")

    signal = np.asarray(mat["Signal"], dtype=float)
    if signal.ndim != 3:
        raise ValueError(f"unexpected Signal shape {signal.shape}")
    n_chars = signal.shape[0]

    def markers(name):
        value = np.asarray(mat[name])
        if value.ndim != 2 or value.shape[0] != n_chars or not np.isfinite(value).all():
            raise ValueError(f"Invalid {name}, expected finite character-by-sample markers")
        return value

    flashing = markers("Flashing")
    stim_code = markers("StimulusCode")
    stim_type = markers("StimulusType") if "StimulusType" in mat else None
    if stim_code.shape != flashing.shape or (stim_type is not None and stim_type.shape != flashing.shape):
        raise ValueError("Inconsistent marker lengths")
    if stim_type is not None and not np.isin(stim_type, [0, 1]).all():
        raise ValueError("Invalid StimulusType")
    sample_axes = [axis for axis in (1, 2) if signal.shape[axis] == flashing.shape[1]]
    if len(sample_axes) != 1:
        raise ValueError("Cannot identify a unique Signal sample axis from Flashing")
    signal = np.moveaxis(signal, sample_axes[0], 2)
    _, n_channels, n_samples = signal.shape

    # MATLAB can store one string for the whole sequence or separate characters.
    target_char = None
    if "TargetChar" in mat:
        chars = np.asarray(mat["TargetChar"]).ravel()
        target_char = "".join(str(np.asarray(c).item()) for c in chars)
        if len(target_char) != n_chars or any(c not in matrix for c in target_char):
            raise ValueError("Expected one valid TargetChar per character")

    i0 = int(round(tmin * sfreq))
    i1 = int(round(tmax * sfreq))
    length = i1 - i0
    if length <= 0:
        raise ValueError("tmax must be greater than tmin")

    epochs, codes, targets, char_ids, reps = [], [], [], [], []
    char_labels = []

    for ci in range(n_chars):
        fl = np.asarray(flashing[ci]).ravel()
        sc = np.asarray(stim_code[ci]).ravel()
        edges = np.flatnonzero(np.diff((fl > 0).astype(int)) > 0) + 1
        if fl.size and fl[0] > 0:
            edges = np.concatenate([[0], edges])
        if edges.size == 0:
            continue

        label = ""
        tgt_codes = set()
        if target_char is not None:
            label = target_char[ci]
            pos = np.argwhere(matrix == label)
            if len(pos):
                row, col = int(pos[0][0]), int(pos[0][1])
                tgt_codes = {col + 1, row + 7}
        st = np.asarray(stim_type[ci]).ravel() if stim_type is not None else None

        epoch_id = len(char_labels)
        for k, onset in enumerate(edges):
            start = onset + i0
            stop = onset + i1
            if start < 0 or stop > n_samples:
                continue
            code = int(sc[onset])
            if not 1 <= code <= 12 or code != sc[onset]:
                raise ValueError("Invalid flash code at onset")
            if st is not None:
                is_target = bool(st[onset])
                if tgt_codes and is_target != (code in tgt_codes):
                    raise ValueError("StimulusType and TargetChar disagree")
            else:
                is_target = code in tgt_codes
            epochs.append(signal[ci, :, start:stop])
            codes.append(code)
            targets.append(is_target)
            char_ids.append(epoch_id)
            reps.append(k // 12)
        char_labels.append(label if label else "?")

    if epochs:
        epochs = np.stack(epochs)
    else:
        epochs = np.empty((0, n_channels, length), dtype=float)

    n_reps = (int(np.max(reps)) + 1) if reps else 0
    return {
        "epochs": epochs,
        "sfreq": float(sfreq),
        "ch_names": [f"EEG{i + 1:03d}" for i in range(n_channels)],
        "codes": np.asarray(codes, dtype=int),
        "target": np.asarray(targets, dtype=bool) if stim_type is not None or target_char is not None else None,
        "char_id": np.asarray(char_ids, dtype=int),
        "rep": np.asarray(reps, dtype=int),
        "char_labels": np.asarray(char_labels),
        "n_reps": n_reps,
        "matrix": matrix,
        "source": str(path),
    }


def list_public_datasets():
    """Metadata for the datasets NeuroBridge plans to support."""
    return [
        {
            "id": "bci3-ds2",
            "name": "BCI Competition III Data Set II (Wadsworth P300)",
            "url": "https://www.bbci.de/competition/iii/",
            "channels": 64,
            "sfreq": 240,
            "subjects": 2,
            "note": "Canonical 6x6 row/column speller; registration required.",
        },
        {
            "id": "bnci-2014-008",
            "name": "BNCI 2014-008 P300 speller with ALS patients",
            "url": "https://bnci-horizon-2020.eu/database/data-sets",
            "channels": 8,
            "sfreq": 256,
            "subjects": 8,
            "note": "Clinical population; useful for cross-dataset generalization.",
        },
        {
            "id": "bnci-2015-003",
            "name": "BNCI 2015-003 AMUSE auditory P300",
            "url": "https://nemar.org/dataset/nm000189",
            "channels": 63,
            "sfreq": 250,
            "subjects": 10,
            "note": "Auditory speller; alternative for visual impairment.",
        },
    ]
