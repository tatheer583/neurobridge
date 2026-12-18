"""The LSL adapter consumes recorded sample windows only."""

import mne
import numpy as np
import pytest

from eeg.acquisition.lsl_replay import LSLStreamConsumer


class ReplayBuffer:
    def __init__(self):
        self.info = mne.create_info(["Fz", "Cz", "STI"], 100, ["eeg", "eeg", "stim"])
        self.timestamps = [0, 0, 1.0, 1.01]
        self.units = [(107, 0), (107, -6)]

    def get_channel_units(self, picks):
        assert list(picks) == [0, 1]
        return self.units

    def get_data(self, winsize, picks):
        assert list(picks) == [0, 1]
        return np.tile([[1e-6], [3.0]], (1, len(self.timestamps))), np.asarray(self.timestamps)


def test_overlapping_windows_and_padding():
    reader = LSLStreamConsumer()
    reader._stream = stream = ReplayBuffer()
    first = reader.pull_window(0.04)
    assert first.source_mode == "lsl_replay"
    assert first.channel_names == ("Fz", "Cz")
    np.testing.assert_allclose(first.samples, [[1, 1], [3, 3]])
    assert reader.pull_window(0.04).samples.shape == (2, 0)
    stream.timestamps = [1, 1.01, 1.02, 1.03]
    chunk = reader.pull_window(0.04)
    np.testing.assert_array_equal(chunk.timestamps, [1.02, 1.03])
    stream.timestamps = [1.08, 1.09]
    with pytest.raises(ValueError, match="gap"):
        reader.pull_window(0.04)


@pytest.mark.parametrize("times", [[1.0, 1.0], [2, 1], [np.nan], [1, 1.1], [1, 0]])
def test_bad_timing(times):
    reader = LSLStreamConsumer()
    reader._stream = stream = ReplayBuffer()
    stream.timestamps = times
    with pytest.raises(ValueError):
        reader.pull_window(0.04)


def test_replay_cannot_claim_live_or_change_montage():
    with pytest.raises(ValueError, match="replay"):
        LSLStreamConsumer(source_mode="hardware_live")
    reader = LSLStreamConsumer()
    reader._stream = stream = ReplayBuffer()
    stream.units[1] = (0, 0)
    with pytest.raises(ValueError, match="unit"):
        reader.pull_window(0.04)
    stream.units[1] = (107, -6)
    assert reader.pull_window(0.04).samples.shape == (2, 2)
    stream.info.rename_channels({"Cz": "Pz"})
    with pytest.raises(ValueError, match="changed"):
        reader.pull_window(0.04)
