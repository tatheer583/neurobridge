"""Strictly causal EEG epoch artifact detection and quality scoring."""

from __future__ import annotations

import numpy as np
from scipy.stats import kurtosis


class CausalArtifactGate:
    """Computes an instantaneous causal quality/artifact score in ``[0.0, 1.0]``.

    Unlike offline rejection that drops epochs and hides communication delays,
    this gate preserves every trial and returns a reliability score
    (``0.0`` = clean, ``1.0`` = severe ocular/muscle/flatline contamination).
    """

    causal: bool = True

    def __init__(
        self,
        ptp_threshold_uv: float = 150.0,
        flatline_std_uv: float = 0.5,
        kurtosis_threshold: float = 8.0,
    ) -> None:
        if not all(0 < x < np.inf for x in (ptp_threshold_uv, flatline_std_uv, kurtosis_threshold)):
            raise ValueError("Quality thresholds must be finite and positive")
        self.ptp_threshold_uv = float(ptp_threshold_uv)
        self.flatline_std_uv = float(flatline_std_uv)
        self.kurtosis_threshold = float(kurtosis_threshold)

    def score_epoch(self, epoch_uv: np.ndarray) -> float:
        """Score an epoch ``(n_channels, n_times)`` in microvolts."""
        x = np.asarray(epoch_uv, dtype=np.float64)
        if x.ndim != 2 or x.size == 0 or not np.isfinite(x).all():
            return 1.0

        ptp = np.ptp(x, axis=1)
        stds = np.std(x, axis=1)
        active = stds >= self.flatline_std_uv
        if not active.any():
            return 1.0
        kurts = np.zeros_like(stds)
        kurts[active] = np.abs(kurtosis(x[active], axis=1, fisher=True))

        amp_ratio = float(np.mean(ptp > self.ptp_threshold_uv))
        flat_ratio = float(np.mean(stds < self.flatline_std_uv))
        kurt_ratio = float(np.mean(np.nan_to_num(kurts, nan=0.0) > self.kurtosis_threshold))

        score = 0.55 * amp_ratio + 0.25 * flat_ratio + 0.20 * kurt_ratio
        return float(np.clip(score, 0.0, 1.0))

    def score_batch(self, epochs_uv: np.ndarray) -> np.ndarray:
        """Score a batch of epochs ``(n_epochs, n_channels, n_times)``."""
        if np.ndim(epochs_uv) != 3:
            raise ValueError("Expected epochs by channels by time")
        return np.array([self.score_epoch(ep) for ep in epochs_uv], dtype=np.float32)
