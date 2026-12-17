import numpy as np
import pytest

from eeg.data.bnci008 import cohort_files, pulse_starts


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
