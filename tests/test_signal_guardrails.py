import numpy as np
import pytest

from eeg.artifact_detection.quality import CausalArtifactGate


@pytest.mark.parametrize("bad", [0, np.nan, np.inf])
def test_missing_signal(bad):
    assert CausalArtifactGate().score_epoch(np.full((3, 20), bad)) == 1
