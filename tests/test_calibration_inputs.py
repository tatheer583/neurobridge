import numpy as np
import pytest
from scipy.special import expit

from models.calibration import AffineCalibration, TemperatureScaler, brier_score, negative_log_likelihood


def test_intercept():
    logits = np.zeros((60, 2))
    y = np.arange(60) % 6 == 0
    cal = AffineCalibration().fit(logits, y)
    assert expit(cal.intercept) == pytest.approx(1 / 6, abs=0.001)
    assert cal.slope > 0
    assert negative_log_likelihood(cal.transform(logits), y) < negative_log_likelihood(logits, y)
    with pytest.raises(ValueError):
        cal.fit(logits, np.ones(60))


def test_invalid_calibration_inputs():
    for temp in [0, -1, np.inf, np.nan]:
        with pytest.raises(ValueError):
            TemperatureScaler(temp)
    for p, y in [([[0.2, 0.4]], [1]), ([[0, 1]], [-1]), ([[np.nan, 1]], [0]), ([], [])]:
        with pytest.raises(ValueError):
            brier_score(p, y)
