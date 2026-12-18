"""Research-only EEG playback over Lab Streaming Layer (MNE-LSL)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import mne
import numpy as np

from eeg.schemas import EEGChunk


@contextmanager
def lsl_raw_replay(
    raw: mne.io.BaseRaw,
    stream_name: str = "NeuroBridge-Replay",
    chunk_size: int = 16,
    n_repeat: int = 1,
) -> Iterator[object]:
    """Context manager streaming an MNE ``Raw`` recording in real time via MNE-LSL.

    Use only with recordings approved for streaming on the configured LSL network.
    """
    from mne_lsl.player import PlayerLSL

    player = PlayerLSL(
        raw,
        chunk_size=chunk_size,
        n_repeat=n_repeat,
        name=stream_name,
    )
    player.start()
    try:
        yield player
    finally:
        player.stop()


class LSLStreamConsumer:
    """Consume new replay EEG once, in microvolts. No hardware or marker fusion."""

    def __init__(
        self,
        stream_name: str = "NeuroBridge-Replay",
        bufsize_s: float = 5.0,
        source_mode: str = "lsl_replay",
    ) -> None:
        if source_mode != "lsl_replay":
            raise ValueError("Only lsl_replay is supported by this adapter")
        if not np.isfinite(bufsize_s) or bufsize_s <= 0:
            raise ValueError("Invalid replay buffer duration")
        self.stream_name = stream_name
        self.bufsize_s = bufsize_s
        self._stream = None
        self._last: float | None = None
        self._layout = None

    def connect(self, timeout: float = 5.0) -> None:
        from mne_lsl.stream import StreamLSL

        if self._stream is not None:
            raise RuntimeError("Disconnect the current replay before reconnecting")
        stream = StreamLSL(bufsize=self.bufsize_s, name=self.stream_name)
        stream.connect(acquisition_delay=0.01, timeout=timeout)
        self._stream = stream

    def disconnect(self) -> None:
        if self._stream is not None:
            self._stream.disconnect()
            self._stream = None
        self._last = self._layout = None

    def pull_window(self, duration_s: float) -> EEGChunk:
        if self._stream is None:
            raise RuntimeError("Call connect() before pulling EEG chunks.")
        if not np.isfinite(duration_s) or not 0 < duration_s <= self.bufsize_s:
            raise ValueError("Window must fit inside the replay buffer")
        info = self._stream.info
        rate = float(info["sfreq"])
        picks = mne.pick_types(info, eeg=True, exclude="bads")
        names = tuple(info["ch_names"][i] for i in picks)
        if not names or not np.isfinite(rate) or rate <= 0:
            raise ValueError("Expected regular EEG channels")
        units = tuple(self._stream.get_channel_units(picks=picks))
        # FIFF unit 107 denotes volts. Reject arbitrary or missing units.
        if len(units) != len(names) or any(u != 107 or m not in (0, -3, -6) for u, m in units):
            raise ValueError("Unsupported replay channel unit")
        layout = (rate, names, units)
        if self._layout is not None and layout != self._layout:
            raise ValueError("Replay layout changed, reconnect and reset processing")
        data, timestamps = self._stream.get_data(winsize=duration_s, picks=picks)
        times = np.asarray(timestamps, dtype=np.float64)
        values = np.asarray(data, dtype=np.float64)
        if times.ndim != 1 or values.shape != (len(names), len(times)) or not np.isfinite(times).all():
            raise ValueError("Invalid replay sample or timestamp shape")
        # StreamLSL pads its initial circular buffer with leading timestamp zeros.
        times = np.trim_zeros(times, "f")
        if len(times) and (times[0] <= 0 or np.any(np.diff(times) <= 0)):
            raise ValueError("Replay timestamps must be positive and increasing")
        if self._last is not None:
            if not len(times) or times[-1] < self._last:
                raise ValueError("Replay clock moved backwards, reconnect and reset processing")
            times = times[times > self._last]
        previous = times if self._last is None else np.r_[self._last, times]
        if np.any(np.abs(np.diff(previous) * rate - 1) > 0.5):
            raise ValueError("Replay timing gap, reconnect and reset processing")
        scales = np.array([10.0 ** (6 + exponent) for _, exponent in units])
        samples = values[:, values.shape[1] - len(times):] * scales[:, None]
        chunk = EEGChunk(
            samples=samples.astype(np.float32),
            timestamps=times.copy(),
            sfreq=rate,
            channel_names=names,
        )
        self._layout = layout
        if len(times):
            self._last = float(times[-1])
        return chunk
