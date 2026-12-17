import numpy as np
import pytest

from eeg.data.bnci008 import cohort_files, ordered_events, pulse_starts


def test_onsets():
    assert pulse_starts([2, 2, 0, 2, 0, 3, 3]).tolist() == [0, 3, 5]
    for bad in ([2, 3], [-1], [13], [np.nan], []):
        with pytest.raises(ValueError):
            pulse_starts(bad)


def test_incomplete_cache(tmp_path):
    folder = tmp_path / "008-2014"
    folder.mkdir()
    (folder / "A01.mat").touch()
    with pytest.raises(ValueError, match="A08"):
        cohort_files(tmp_path)


def test_sequence_integrity():
    stim = np.zeros(4200 * 64)
    stim[::64] = np.tile(np.arange(1, 13), 350)
    trials = 1 + np.arange(35) * 120 * 64
    starts, codes = ordered_events(stim, trials)
    assert starts.size == 4200 and codes.shape == (35, 10, 12)
    with pytest.raises(ValueError, match="aligned"):
        ordered_events(stim, trials + 1)
    stim[0] = 2
    with pytest.raises(ValueError, match="twelve"):
        ordered_events(stim, trials)


def test_row_first():
    from eeg.data.bnci008 import target_positions

    codes = np.array([[np.arange(12), np.arange(11, -1, -1)]])
    labels = 1 + np.isin(codes, [2, 11]).astype(int)
    assert target_positions(codes, labels).item() == 17
    labels[0, 1, 0] = 1
    with pytest.raises(ValueError, match="constant"):
        target_positions(codes, labels)
