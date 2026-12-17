import numpy as np

from eeg.data.bnci008 import Recording
from models.evaluation.personalization import block


def test_nonoverlap():
    r = Recording(np.arange(4200), np.arange(4200), np.zeros((35, 10, 12)), np.arange(35))
    test = block(r, 15, 35)
    for k in [5, 10, 15]:
        prefix = block(r, 0, k)
        assert prefix.features.max() < test.features.min()
        assert len(prefix.targets) == k * 120
        assert test.truth.tolist() == list(range(15, 35))
