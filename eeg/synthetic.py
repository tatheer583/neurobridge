"""Synthetic P300 speller recording generator.

The generator lays out a realistic 6x6 row/column oddball session:
per character, ``n_reps`` block-randomized repetitions of the 12 rows/columns,
each flash 100 ms followed by 75 ms of blank. A P300/N200 template is added on
the two target stimuli of each repetition (the target's row and column).

This lets the whole pipeline (preprocessing -> epoching -> decoding) run and be
tested without downloading a dataset or owning EEG hardware.
"""

from __future__ import annotations

import numpy as np

# 8-channel 10-20 subset, good enough to demonstrate the pipeline.
CH_NAMES = ["Fz", "Cz", "Pz", "Oz", "P3", "P4", "C3", "C4"]
_SPATIAL_WEIGHTS = {
    "Fz": 0.55,
    "Cz": 0.75,
    "Pz": 1.00,
    "Oz": 0.60,
    "P3": 0.80,
    "P4": 0.80,
    "C3": 0.40,
    "C4": 0.40,
}
DEFAULT_SFREQ = 240.0

_FLASH_S = 0.100
_ISI_S = 0.075
_LEADING_S = 0.5
_TRAILING_S = 1.0


def p300_template(sfreq, duration=0.8, lat_p3=0.30, lat_n2=0.20):
    """A simple P300 (positive) + N200 (negative) ERP template in arbitrary units."""
    t = np.arange(int(round(duration * sfreq)), dtype=float) / float(sfreq)
    p3 = np.exp(-0.5 * ((t - lat_p3) / 0.08) ** 2)
    n2 = -0.6 * np.exp(-0.5 * ((t - lat_n2) / 0.04) ** 2)
    return p3 + n2


def make_recording(
    n_chars=40,
    n_reps=15,
    sfreq=DEFAULT_SFREQ,
    seed=0,
    char_labels=None,
    noise_std=1.0,
    p300_amp=4.0,
    artifact_prob=0.0,
):
    """Generate a synthetic continuous P300 speller recording.

    Returns a dict with ``signal`` (n_channels, n_samples), ``sfreq``,
    ``ch_names``, per-stimulus ``onsets`` / ``codes`` / ``target`` / ``char_id``
    / ``rep``, plus ``char_labels``, ``n_reps`` and the character ``matrix``.
    """
    from paradigms.p300.speller import CHARS, MATRIX

    rng = np.random.default_rng(seed)
    n_ch = len(CH_NAMES)
    sfreq = float(sfreq)

    if char_labels is None:
        char_labels = rng.choice(np.array(CHARS), size=n_chars, replace=True)
    char_labels = np.asarray(char_labels)
    n_chars = len(char_labels)

    flash = int(round(_FLASH_S * sfreq))
    isi = int(round(_ISI_S * sfreq))
    step = flash + isi
    leading = int(round(_LEADING_S * sfreq))
    trailing = int(round(_TRAILING_S * sfreq))
    seg = n_reps * 12 * step
    n_samples = n_chars * (leading + seg + trailing)

    signal = rng.normal(0.0, noise_std, size=(n_ch, n_samples))

    template = p300_template(sfreq)
    spatial = np.array([_SPATIAL_WEIGHTS[ch] for ch in CH_NAMES])[:, None]
    template_2d = spatial * p300_amp * template[None, :]

    onsets, codes, targets, char_ids, reps = [], [], [], [], []

    for ci, char in enumerate(char_labels):
        row, col = np.argwhere(MATRIX == char)[0]
        target_codes = {int(col) + 1, int(row) + 7}
        base = ci * (leading + seg + trailing) + leading

        for r in range(n_reps):
            order = rng.permutation(np.arange(1, 13))
            for k, code in enumerate(order):
                onset = base + (r * 12 + k) * step
                onsets.append(onset)
                codes.append(int(code))
                is_target = int(code) in target_codes
                targets.append(is_target)
                char_ids.append(ci)
                reps.append(r)
                if is_target:
                    signal[:, onset : onset + template_2d.shape[1]] += template_2d

    if artifact_prob > 0:
        _add_blink_artifacts(signal, sfreq, rng, artifact_prob)

    return {
        "signal": signal,
        "sfreq": sfreq,
        "ch_names": list(CH_NAMES),
        "onsets": np.asarray(onsets, dtype=int),
        "codes": np.asarray(codes, dtype=int),
        "target": np.asarray(targets, dtype=bool),
        "char_id": np.asarray(char_ids, dtype=int),
        "rep": np.asarray(reps, dtype=int),
        "char_labels": char_labels,
        "n_reps": int(n_reps),
        "matrix": MATRIX,
        "source": "synthetic",
    }


def _add_blink_artifacts(signal, sfreq, rng, prob):
    """Inject occasional large low-frequency frontal deflections (eye blinks)."""
    n_ch, n_samples = signal.shape
    n_art = int(n_samples * prob / sfreq)
    if n_art <= 0:
        return
    dur = int(0.4 * sfreq)
    t = np.arange(dur) / sfreq
    bump = np.exp(-0.5 * ((t - 0.2) / 0.06) ** 2) * 40.0
    frontal = np.zeros(n_ch)
    for i, ch in enumerate(CH_NAMES):
        if ch.startswith("F") or ch in ("C3", "C4"):
            frontal[i] = 1.0
    for _ in range(n_art):
        start = int(rng.integers(0, max(1, n_samples - dur)))
        signal[:, start : start + dur] += frontal[:, None] * bump[None, :]
