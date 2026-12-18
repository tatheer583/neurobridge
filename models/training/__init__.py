"""Training and evaluation orchestration (synthetic P300 + PyTorch/multi-platform trainers)."""

from __future__ import annotations

import numpy as np

from eeg.epochs import extract_epochs
from eeg.preprocessing import bandpass_filter, notch_filter, preprocess_recording, resample
from models.evaluation import (
    accuracy_vs_repetitions,
    character_accuracy,
    decode_characters,
    information_transfer_rate,
    single_trial_auc,
)
from models.xdawn_lda import XdawnLDA


def build_epochs(
    rec,
    tmin=-0.2,
    tmax=0.8,
    l_freq=0.1,
    h_freq=20.0,
    notch=None,
    target_sfreq=None,
):
    """Turn a recording dict into filtered epochs + aligned metadata."""
    sfreq = float(rec["sfreq"])
    ch_names = rec.get("ch_names")

    if rec.get("epochs") is not None:
        X = np.asarray(rec["epochs"], dtype=float)
        sfreq_out = sfreq
        if notch is not None:
            X = notch_filter(X, sfreq_out, freq=notch)
        X = bandpass_filter(X, sfreq_out, l_freq=l_freq, h_freq=h_freq)
        X, sfreq_out = resample(X, sfreq_out, target_sfreq, axis=-1)
        y = np.asarray(rec["target"]) if rec["target"] is not None else None
        codes = np.asarray(rec["codes"])
        char_ids = np.asarray(rec["char_id"])
        reps = np.asarray(rec["rep"])
    else:
        x = np.asarray(rec["signal"], dtype=float)
        x, sfreq_out = preprocess_recording(
            x,
            sfreq,
            l_freq=l_freq,
            h_freq=h_freq,
            notch=notch,
            target_sfreq=target_sfreq,
        )
        scale = sfreq_out / sfreq
        onsets = np.round(np.asarray(rec["onsets"], dtype=float) * scale).astype(int)
        X, valid = extract_epochs(x, sfreq_out, onsets, tmin=tmin, tmax=tmax)
        y = np.asarray(rec["target"])[valid]
        codes = np.asarray(rec["codes"])[valid]
        char_ids = np.asarray(rec["char_id"])[valid]
        reps = np.asarray(rec["rep"])[valid]

    return {
        "X": X,
        "y": y,
        "codes": codes,
        "char_id": char_ids,
        "rep": reps,
        "char_labels": np.asarray(rec["char_labels"]),
        "sfreq": sfreq_out,
        "ch_names": ch_names,
    }


def _true_chars(char_labels):
    return {i: str(lab) for i, lab in enumerate(np.asarray(char_labels).ravel())}


def run_pipeline(
    train_rec,
    test_rec,
    n_components=4,
    tmin=-0.2,
    tmax=0.8,
    l_freq=0.1,
    h_freq=20.0,
    notch=None,
    target_sfreq=None,
    seconds_per_selection=None,
    return_model=False,
):
    """Train on ``train_rec`` and evaluate on ``test_rec``."""
    if train_rec.get("target") is None or test_rec.get("target") is None:
        raise ValueError("Training and evaluation require flash ground truth")
    if "?" in test_rec["char_labels"] or not len(test_rec["char_labels"]):
        raise ValueError("Character evaluation requires TargetChar ground truth")
    if not len(train_rec["target"]) or not len(test_rec["target"]):
        raise ValueError("No usable epochs for training or evaluation")
    train = build_epochs(
        train_rec,
        tmin=tmin,
        tmax=tmax,
        l_freq=l_freq,
        h_freq=h_freq,
        notch=notch,
        target_sfreq=target_sfreq,
    )
    test = build_epochs(
        test_rec,
        tmin=tmin,
        tmax=tmax,
        l_freq=l_freq,
        h_freq=h_freq,
        notch=notch,
        target_sfreq=target_sfreq,
    )

    model = XdawnLDA(
        n_components=n_components,
        sfreq=train["sfreq"],
        ch_names=train["ch_names"],
    )
    model.fit(train["X"], train["y"])

    scores = model.decision_function(test["X"])
    auc = single_trial_auc(test["y"], scores)

    true_chars = _true_chars(test["char_labels"])
    n_reps_test = int(test["rep"].max()) + 1 if len(test["rep"]) else 0
    acc_by_rep = accuracy_vs_repetitions(
        scores, test["codes"], test["char_id"], test["rep"], true_chars, n_reps_test
    )
    preds = decode_characters(scores, test["codes"], test["char_id"], test["rep"])
    final_acc = character_accuracy(preds, true_chars)

    if seconds_per_selection is None:
        seconds_per_selection = n_reps_test * 12 * (0.100 + 0.075)
    itr = information_transfer_rate(final_acc, 36, seconds_per_selection)

    result = {
        "single_trial_auc": auc,
        "single_trial_auc_reason": "missing_classes" if auc is None else None,
        "character_accuracy": final_acc,
        "accuracy_vs_repetitions": acc_by_rep,
        "itr_bits_per_min": itr,
        "n_reps": n_reps_test,
        "n_train_epochs": int(len(train["y"])),
        "n_test_epochs": int(len(test["y"])),
        "seconds_per_selection": seconds_per_selection,
        "sfreq": train["sfreq"],
        "n_components": n_components,
        "predictions": preds,
        "true_chars": true_chars,
    }
    if return_model:
        result["model"] = model
    return result


__all__ = ["build_epochs", "run_pipeline"]
