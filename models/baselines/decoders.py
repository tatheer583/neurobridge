"""Classical, Riemannian geometry, and zero-calibration SSVEP baseline decoders."""

from __future__ import annotations

import time
from typing import Any

import joblib
import numpy as np
from pyriemann.estimation import Covariances, XdawnCovariances
from pyriemann.tangentspace import TangentSpace
from scipy.signal import butter, sosfilt
from sklearn.cross_decomposition import CCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class XDawnRiemannianDecoder:
    """P300 baseline: xDAWN spatial filtering -> ERP Covariances -> Tangent Space -> LR."""

    def __init__(self, nfilter: int = 4, c_reg: float = 1.0) -> None:
        self.name = "xdawn_riemannian_lr"
        self.nfilter = nfilter
        self.c_reg = c_reg
        self.pipeline = Pipeline(
            [
                ("xdawn_cov", XdawnCovariances(nfilter=nfilter, estimator="oas")),
                ("ts", TangentSpace(metric="logeuclid")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=c_reg,
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=42,
                    ),
                ),
            ]
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> XDawnRiemannianDecoder:
        self.pipeline.fit(X.astype(np.float64), y.astype(np.int64))
        return self

    def predict_logits(self, X: np.ndarray) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        dec = self.pipeline.decision_function(X.astype(np.float64))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if dec.ndim == 1:
            logits = np.column_stack([-0.5 * dec, 0.5 * dec])
        else:
            logits = dec
        return logits.astype(np.float64), elapsed_ms / max(len(X), 1)

    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str) -> XDawnRiemannianDecoder:
        return joblib.load(path)


class RiemannianTSDecoder:
    """Motor Imagery baseline: OAS Spatial Covariances -> Tangent Space -> Regularized LR."""

    def __init__(self, c_reg: float = 1.0) -> None:
        self.name = "riemannian_ts_lr"
        self.c_reg = c_reg
        self.pipeline = Pipeline(
            [
                ("cov", Covariances(estimator="oas")),
                ("ts", TangentSpace(metric="logeuclid")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=c_reg,
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=42,
                    ),
                ),
            ]
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> RiemannianTSDecoder:
        self.pipeline.fit(X.astype(np.float64), y.astype(np.int64))
        return self

    def predict_logits(self, X: np.ndarray) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        dec = self.pipeline.decision_function(X.astype(np.float64))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if dec.ndim == 1:
            logits = np.column_stack([-0.5 * dec, 0.5 * dec])
        else:
            logits = dec
        return logits.astype(np.float64), elapsed_ms / max(len(X), 1)

    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str) -> RiemannianTSDecoder:
        return joblib.load(path)


class FBCCADecoder:
    """Training-free Filter Bank Canonical Correlation Analysis (Chen et al., 2015).

    Strictly causal sub-band filtering (``sosfilt``) + sinusoidal harmonic templates
    for zero-calibration SSVEP decoding.
    """

    def __init__(
        self,
        frequencies: list[float],
        sfreq: float,
        n_harmonics: int = 3,
        n_subbands: int = 5,
        a: float = 1.25,
        b: float = 0.25,
        logit_scale: float = 8.0,
    ) -> None:
        self.name = "fbcca_zero_cal"
        self.frequencies = [float(f) for f in frequencies]
        self.sfreq = float(sfreq)
        self.n_harmonics = n_harmonics
        self.n_subbands = n_subbands
        self.weights = np.array([(k + 1) ** (-a) + b for k in range(n_subbands)], dtype=np.float64)
        self.logit_scale = float(logit_scale)

        nyq = 0.5 * self.sfreq
        self._filters: list[np.ndarray] = []
        base_low = max(6.0, min(self.frequencies) - 2.0)
        high_cut = min(nyq - 2.0, 88.0)
        step = max(2.0, min(8.0, (high_cut - base_low) / max(n_subbands + 1, 2)))
        for idx in range(n_subbands):
            low = min(base_low + idx * step, high_cut - 4.0)
            sos = butter(4, [low, high_cut], btype="bandpass", fs=self.sfreq, output="sos")
            self._filters.append(sos)

    def _reference_signals(self, freq: float, n_times: int) -> np.ndarray:
        t = np.arange(n_times, dtype=np.float64) / self.sfreq
        cols = []
        for h in range(1, self.n_harmonics + 1):
            angle = 2.0 * np.pi * h * freq * t
            cols.append(np.sin(angle))
            cols.append(np.cos(angle))
        return np.column_stack(cols)

    def _max_cca_corr(self, X_t: np.ndarray, Y_ref: np.ndarray) -> float:
        cca = CCA(n_components=1, max_iter=200)
        u, v = cca.fit_transform(X_t, Y_ref)
        corr = float(np.corrcoef(u[:, 0], v[:, 0])[0, 1])
        return corr if np.isfinite(corr) else 0.0

    def predict_logits(self, X: np.ndarray) -> tuple[np.ndarray, float]:
        """Compute weighted harmonic FBCCA scores scaled to logits."""
        t0 = time.perf_counter()
        n_epochs, _n_ch, n_times = X.shape
        refs = [self._reference_signals(f, n_times) for f in self.frequencies]
        scores = np.zeros((n_epochs, len(self.frequencies)), dtype=np.float64)

        for i in range(n_epochs):
            ep = X[i].astype(np.float64)
            for m, sos in enumerate(self._filters):
                ep_sub = sosfilt(sos, ep, axis=1).T  # (n_times, n_channels)
                w = self.weights[m]
                for c_idx, ref in enumerate(refs):
                    r = self._max_cca_corr(ep_sub, ref)
                    scores[i, c_idx] += w * (r**2)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        # Normalize per-trial scale into clean logits for temperature scaling / BDS
        logits = scores * self.logit_scale
        return logits, elapsed_ms / max(n_epochs, 1)

    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str) -> Any:
        return joblib.load(path)
