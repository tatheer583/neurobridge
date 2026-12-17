"""Posterior probability calibration and uncertainty metrics for BCI decoders."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import log_softmax, softmax


def _validated(values, labels):
    x = np.asarray(values, dtype=float)
    y = np.asarray(labels)
    if x.ndim != 2 or not len(x) or x.shape[1] < 2 or not np.isfinite(x).all():
        raise ValueError("Expected nonempty finite N by K scores with K >= 2")
    if y.shape != (len(x),) or not np.isin(y, np.arange(x.shape[1])).all():
        raise ValueError("Expected one valid class index per observation")
    return x, y.astype(int)


def negative_log_likelihood(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Compute mean categorical cross-entropy (NLL) from logits."""
    logits, y_true = _validated(logits, y_true)
    log_p = log_softmax(logits, axis=-1)
    return float(-np.mean(log_p[np.arange(len(y_true)), y_true]))


def _probabilities(probs, labels):
    x, y = _validated(probs, labels)
    if (x < 0).any() or (x > 1).any() or not np.allclose(x.sum(axis=1), 1):
        raise ValueError("Expected normalized probabilities")
    return x, y


def brier_score(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Compute multi-class Brier score (mean squared probability error)."""
    probs, y_true = _probabilities(probs, y_true)
    n_classes = probs.shape[1]
    one_hot = np.eye(n_classes, dtype=np.float64)[y_true]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def expected_calibration_error(
    probs: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 15,
    adaptive: bool = True,
) -> float:
    """Compute Expected Calibration Error (ECE) using adaptive quantile or uniform bins."""
    probs, y_true = _probabilities(probs, y_true)
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    correctness = (predictions == y_true).astype(np.float64)

    n = len(y_true)
    if n_bins < 1:
        raise ValueError("Expected positive bin count")

    if adaptive:
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.quantile(confidences, quantiles)
        edges[0] = -1e-9
        edges[-1] = 1.0 + 1e-9
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        edges[0] = -1e-9
        edges[-1] = 1.0 + 1e-9

    ece = 0.0
    for i in range(n_bins):
        mask = (confidences > edges[i]) & (confidences <= edges[i + 1])
        count = int(np.sum(mask))
        if count == 0:
            continue
        acc_bin = float(np.mean(correctness[mask]))
        conf_bin = float(np.mean(confidences[mask]))
        ece += (count / float(n)) * abs(acc_bin - conf_bin)
    return float(ece)


def reliability_diagram_bins(
    probs: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(bin_confidences, bin_accuracies, bin_counts)`` for reliability plots."""
    probs, y_true = _probabilities(probs, y_true)
    if n_bins < 1:
        raise ValueError("Expected positive bin count")
    conf = np.max(probs, axis=1)
    corr = (np.argmax(probs, axis=1) == y_true).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    confs, accs, counts = [], [], []
    for i in range(n_bins):
        if i == 0:
            mask = (conf >= edges[i]) & (conf <= edges[i + 1])
        else:
            mask = (conf > edges[i]) & (conf <= edges[i + 1])
        c = int(np.sum(mask))
        counts.append(c)
        if c > 0:
            confs.append(float(np.mean(conf[mask])))
            accs.append(float(np.mean(corr[mask])))
        else:
            confs.append(0.5 * (edges[i] + edges[i + 1]))
            accs.append(np.nan)
    return np.array(confs), np.array(accs), np.array(counts)


class TemperatureScaler:
    """Post-hoc / online-adaptable temperature scaling calibrator (Guo et al., 2017).

    Scales model logits by ``1 / temperature`` to minimize NLL without altering argmax
    accuracy. Verify calibration on held-out observations.
    """

    def __init__(self, temperature: float = 1.0, bounds: tuple[float, float] = (0.1, 10.0)) -> None:
        self.temperature = float(temperature)
        if not (
            np.isfinite(self.temperature) and self.temperature > 0 and 0 < bounds[0] < bounds[1] < np.inf
        ):
            raise ValueError("Temperature and ordered bounds must be finite and positive")
        self.bounds = bounds

    def fit(self, val_logits: np.ndarray, val_y: np.ndarray) -> TemperatureScaler:
        logits, y = _validated(val_logits, val_y)

        def loss(tau: float) -> float:
            return negative_log_likelihood(logits / tau, y)

        res = minimize_scalar(loss, bounds=self.bounds, method="bounded")
        if not res.success or not np.isfinite(res.fun):
            raise ValueError("Temperature fit failed")
        self.temperature = float(np.clip(res.x, self.bounds[0], self.bounds[1]))
        return self

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        scaled = np.asarray(logits, dtype=np.float64) / self.temperature
        return softmax(scaled, axis=-1)

    def predict_log_proba(self, logits: np.ndarray) -> np.ndarray:
        scaled = np.asarray(logits, dtype=np.float64) / self.temperature
        return log_softmax(scaled, axis=-1)

    def entropy(self, probs: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
        return -np.sum(p * np.log(p), axis=-1)


class AffineCalibration:
    """Regularized logistic recalibration. Use only source validation logits."""

    def fit(self, logits, y_true):
        logits, y = _validated(logits, y_true)
        if logits.shape[1] != 2 or len(np.unique(y)) != 2:
            raise ValueError("Binary calibration needs both classes")
        gap = logits[:, 1] - logits[:, 0]

        def loss(params):
            a, b = params
            z = a * gap + b
            return np.mean(np.logaddexp(0, z) - y * z) + 1e-5 * (a * a + b * b)

        fit = minimize(loss, [1.0, 0.0], bounds=[(1e-4, 20), (-20, 20)], method="L-BFGS-B")
        if not fit.success or not np.isfinite(fit.fun):
            raise ValueError("Affine calibration failed")
        self.slope, self.intercept = map(float, fit.x)
        return self

    def transform(self, logits):
        if not hasattr(self, "slope"):
            raise ValueError("Fit the calibrator first")
        x = np.asarray(logits, dtype=float)
        if x.ndim != 2 or x.shape[1] != 2 or not np.isfinite(x).all():
            raise ValueError("Expected finite binary logits")
        return np.column_stack([np.zeros(len(x)), self.slope * (x[:, 1] - x[:, 0]) + self.intercept])
