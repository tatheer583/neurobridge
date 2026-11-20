"""Unit and integration tests for the NeuroBridge P300 pipeline."""

import numpy as np

from eeg.epochs import extract_epochs
from eeg.synthetic import CH_NAMES, make_recording
from models.evaluation import decode_characters, information_transfer_rate
from models.training import run_pipeline
from paradigms.p300.sequence import make_sequence
from paradigms.p300.speller import (
    CHARS,
    MATRIX,
    char_to_codes,
    codes_to_char,
    decode_from_code_scores,
)


def test_sequence_is_block_randomized():
    codes, reps = make_sequence(n_reps=5, rng=np.random.default_rng(0))
    assert len(codes) == 5 * 12
    for r in range(5):
        block = codes[reps == r]
        assert sorted(block) == list(range(1, 13))


def test_char_code_roundtrip():
    for ch in CHARS:
        col, row = char_to_codes(ch)
        assert codes_to_char(col, row) == ch


def test_decoder_from_scores():
    target = "R"
    col, row = char_to_codes(target)
    scores = np.zeros(12)
    scores[col - 1] = 1.0
    scores[row - 1] = 0.9
    scores += np.random.default_rng(1).normal(0, 0.05, 12)
    assert decode_from_code_scores(scores) == target


def test_synthetic_recording_structure():
    rec = make_recording(n_chars=4, n_reps=3, sfreq=128, seed=0)
    assert rec["signal"].shape[0] == len(CH_NAMES)
    n_chars = len(rec["char_labels"])
    assert len(rec["onsets"]) == n_chars * 3 * 12
    for ci in range(n_chars):
        n_target = int(np.sum(rec["target"][rec["char_id"] == ci]))
        assert n_target == 2 * 3


def test_extract_epochs_shape():
    rec = make_recording(n_chars=2, n_reps=2, sfreq=128, seed=0)
    epochs, valid = extract_epochs(
        rec["signal"], rec["sfreq"], rec["onsets"], tmin=-0.2, tmax=0.6
    )
    assert epochs.shape[1] == len(CH_NAMES)
    expected_len = int(round(0.6 * 128)) - int(round(-0.2 * 128))
    assert epochs.shape[2] == expected_len
    assert epochs.shape[0] == int(valid.sum()) == len(rec["onsets"])


def test_end_to_end_pipeline_learns():
    train = make_recording(n_chars=15, n_reps=6, sfreq=128, seed=0)
    test = make_recording(n_chars=8, n_reps=6, sfreq=128, seed=1)
    result = run_pipeline(train, test, n_components=4)
    assert result["single_trial_auc"] > 0.85
    assert result["character_accuracy"] >= 0.75
    assert result["n_test_epochs"] == 8 * 6 * 12


def test_itr_bounds():
    assert information_transfer_rate(1.0, 36, 31.5) > 0
    assert information_transfer_rate(1.0 / 36, 36, 31.5) == 0.0
