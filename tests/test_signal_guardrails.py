import numpy as np
import pytest

from eeg.artifact_detection.quality import CausalArtifactGate


@pytest.mark.parametrize("bad", [0, np.nan, np.inf])
def test_missing_signal(bad):
    assert CausalArtifactGate().score_epoch(np.full((3, 20), bad)) == 1


def test_quality_config():
    with pytest.raises(ValueError):
        CausalArtifactGate(flatline_std_uv=0)
    with pytest.raises(ValueError):
        CausalArtifactGate().score_batch(np.ones((2, 100)))
