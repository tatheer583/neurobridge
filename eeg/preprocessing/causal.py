"""Strictly causal EEG preprocessing and recursive Online Euclidean Alignment (OEA).

All transforms in this module enforce `causal = True`: outputs at sample/trial `t`
depend exclusively on observations at `<= t`, preventing offline-to-online leakage.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import fractional_matrix_power
from scipy.signal import butter, iirnotch, sosfilt, sosfilt_zi, tf2sos


class CausalBandpassFilter:
    """Stateful causal Butterworth bandpass (+ optional mains notch) filter.

    Maintains internal IIR filter state (`zi`) across streaming chunks so chunked
    online processing is bit-for-bit equivalent to continuous causal filtering.
    """

    causal: bool = True

    def __init__(
        self,
        sfreq: float,
        l_freq: float,
        h_freq: float,
        n_channels: int,
        order: int = 4,
        notch_freq: float | None = None,
        notch_q: float = 30.0,
    ) -> None:
        if not (0.0 < l_freq < h_freq < 0.5 * sfreq):
            raise ValueError(f"Invalid bandpass ({l_freq}, {h_freq}) for sampling rate {sfreq} Hz.")
        self.sfreq = sfreq
        self.l_freq = l_freq
        self.h_freq = h_freq
        self.n_channels = n_channels

        self._bp_sos = butter(order, [l_freq, h_freq], btype="bandpass", fs=sfreq, output="sos")
        base_zi = sosfilt_zi(self._bp_sos)  # shape: (n_sections, 2)
        self._bp_zi = np.repeat(base_zi[:, np.newaxis, :], n_channels, axis=1)
        self._initialized = False

        self._notch_sos: np.ndarray | None = None
        self._notch_zi: np.ndarray | None = None
        if notch_freq is not None and 0.0 < notch_freq < 0.5 * sfreq:
            b, a = iirnotch(w0=notch_freq, Q=notch_q, fs=sfreq)
            self._notch_sos = tf2sos(b, a)
            n_zi = sosfilt_zi(self._notch_sos)
            self._notch_zi = np.repeat(n_zi[:, np.newaxis, :], n_channels, axis=1)

    def reset(self) -> None:
        """Reset stateful filter memory (call only at new session boundaries)."""
        base_zi = sosfilt_zi(self._bp_sos)
        self._bp_zi = np.repeat(base_zi[:, np.newaxis, :], self.n_channels, axis=1)
        if self._notch_sos is not None:
            n_zi = sosfilt_zi(self._notch_sos)
            self._notch_zi = np.repeat(n_zi[:, np.newaxis, :], self.n_channels, axis=1)
        self._initialized = False

    def process(self, chunk: np.ndarray) -> np.ndarray:
        """Filter an incoming chunk of shape ``(n_channels, n_samples)`` causally."""
        x = np.asarray(chunk, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] != self.n_channels:
            raise ValueError(f"Expected shape ({self.n_channels}, n_samples), got {x.shape}.")
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite filter input")
        if x.shape[1] == 0:
            return x.astype(np.float32)

        if not self._initialized:
            # Initialize steady-state filter memory from first sample to suppress onset transients
            x0 = x[:, 0]  # (n_channels,)
            if self._notch_zi is not None:
                self._notch_zi = self._notch_zi * x0[np.newaxis, :, np.newaxis]
            self._bp_zi = self._bp_zi * x0[np.newaxis, :, np.newaxis]
            self._initialized = True

        y = x
        if self._notch_sos is not None and self._notch_zi is not None:
            y, self._notch_zi = sosfilt(self._notch_sos, y, axis=1, zi=self._notch_zi)
        y, self._bp_zi = sosfilt(self._bp_sos, y, axis=1, zi=self._bp_zi)
        return y.astype(np.float32)


class OnlineEuclideanAligner:
    """Strictly causal recursive Online Euclidean Alignment (OEA).

    Updates the running spatial covariance estimate solely from trials ``1..t``
    with shrinkage toward an initial prior covariance (default: identity) to keep
    matrix inversion well-conditioned during cold-start trials.
    """

    causal: bool = True

    def __init__(
        self,
        n_channels: int,
        prior_cov: np.ndarray | None = None,
        prior_weight: float = 5.0,
        forgetting_alpha: float | None = None,
        eps: float = 1e-6,
    ) -> None:
        self.n_channels = n_channels
        if n_channels < 1 or not 0 <= prior_weight < np.inf or not 0 < eps < np.inf:
            raise ValueError("Invalid channel count, prior weight or regularization")
        if forgetting_alpha is not None and not 0 < forgetting_alpha <= 1:
            raise ValueError("Forgetting factor must be in (0,1]")
        self.prior_weight = float(prior_weight)
        self.forgetting_alpha = forgetting_alpha
        self.eps = float(eps)

        if prior_cov is None:
            self._prior_cov = np.eye(n_channels, dtype=np.float64)
        else:
            p = np.asarray(prior_cov, dtype=np.float64)
            if p.shape != (n_channels, n_channels):
                raise ValueError(f"prior_cov must have shape {(n_channels, n_channels)}, got {p.shape}.")
            self._prior_cov = 0.5 * (p + p.T)
            if not np.isfinite(p).all() or np.linalg.eigvalsh(self._prior_cov).min() < 0:
                raise ValueError("Prior must be finite and positive semidefinite")

        self._running_cov: np.ndarray | None = None
        self._n_seen: int = 0

    @property
    def n_seen(self) -> int:
        return self._n_seen

    def reset(self) -> None:
        self._running_cov = None
        self._n_seen = 0

    def _trial_covariance(self, epoch: np.ndarray) -> np.ndarray:
        x = np.asarray(epoch, dtype=np.float64)
        x = x - x.mean(axis=1, keepdims=True)
        n_times = max(x.shape[1], 1)
        cov = (x @ x.T) / float(n_times)
        return 0.5 * (cov + cov.T)

    def transform_and_update(self, epoch: np.ndarray) -> np.ndarray:
        """Update running covariance causally with ``epoch`` and return aligned epoch.

        Parameters
        ----------
        epoch:
            EEG epoch array of shape ``(n_channels, n_times)``.
        """
        x = np.asarray(epoch, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] != self.n_channels:
            raise ValueError(f"Expected shape ({self.n_channels}, n_times), got {x.shape}.")

        if x.shape[1] < 2 or not np.isfinite(x).all():
            raise ValueError("Expected two or more finite samples per channel")
        cov_t = self._trial_covariance(x)
        self._n_seen += 1

        if self._running_cov is None:
            self._running_cov = cov_t
        elif self.forgetting_alpha is not None:
            a = float(self.forgetting_alpha)
            self._running_cov = (1.0 - a) * self._running_cov + a * cov_t
        else:
            gamma = 1.0 / float(self._n_seen)
            self._running_cov = (1.0 - gamma) * self._running_cov + gamma * cov_t

        # Shrinkage toward prior covariance (stabilizes cold start when n_seen < n_channels)
        lam = self.prior_weight / (self.prior_weight + float(self._n_seen))
        trace_scale = float(np.trace(self._running_cov)) / float(self.n_channels)
        scaled_prior = self._prior_cov * max(trace_scale, self.eps)
        r_hat = (1.0 - lam) * self._running_cov + lam * scaled_prior
        r_hat = r_hat + self.eps * np.eye(self.n_channels, dtype=np.float64)

        inv_sqrt = np.real(fractional_matrix_power(r_hat, -0.5))
        aligned = inv_sqrt @ x
        return aligned.astype(np.float32)
