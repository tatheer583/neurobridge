"""Hardware-parity real-time EEG streaming replay over Lab Streaming Layer (MNE-LSL)."""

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

    Uses ``mne_lsl.player.PlayerLSL`` so downstream consumers read an identical LSL
    stream whether data comes from a public MOABB dataset or physical EEG hardware.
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
    """Thin typed wrapper around ``mne_lsl.stream.StreamLSL`` returning ``EEGChunk``."""

    def __init__(
        self,
        stream_name: str = "NeuroBridge-Replay",
        bufsize_s: float = 5.0,
        source_mode: str = "lsl_replay",
    ) -> None:
        self.stream_name = stream_name
        self.bufsize_s = bufsize_s
        self.source_mode = source_mode
        self._stream = None

    def connect(self, timeout: float = 5.0) -> None:
        from mne_lsl.stream import StreamLSL

        stream = StreamLSL(bufsize=self.bufsize_s, name=self.stream_name)
        stream.connect(acquisition_delay=0.01, timeout=timeout)
        self._stream = stream

    def disconnect(self) -> None:
        if self._stream is not None:
            self._stream.disconnect()
            self._stream = None

    def pull_window(self, duration_s: float) -> EEGChunk:
        if self._stream is None:
            raise RuntimeError("Call connect() before pulling EEG chunks.")
        data, timestamps = self._stream.get_data(winsize=duration_s)
        info = self._stream.info
        return EEGChunk(
            samples=np.asarray(data, dtype=np.float32),
            timestamps=np.asarray(timestamps, dtype=np.float64),
            sfreq=float(info["sfreq"]),
            channel_names=tuple(info["ch_names"]),
            source_mode=self.source_mode,  # type: ignore[arg-type]
        )
