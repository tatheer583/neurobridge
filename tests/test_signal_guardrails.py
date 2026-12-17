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


def test_filter_after_gap():
    from eeg.preprocessing.causal import CausalBandpassFilter

    a, b = [CausalBandpassFilter(128, 1, 20, 2) for _ in range(2)]
    x = np.random.default_rng(42).normal(size=(2, 64))
    a.process(x)
    b.process(x)
    with pytest.raises(ValueError):
        a.process(x * np.nan)
    np.testing.assert_array_equal(a.process(x), b.process(x))


@pytest.mark.parametrize(
    "config", [dict(prior_weight=-1), dict(eps=0), dict(forgetting_alpha=2), dict(prior_cov=-np.eye(2))]
)
def test_invalid_alignment(config):
    from eeg.preprocessing.causal import OnlineEuclideanAligner

    with pytest.raises(ValueError):
        OnlineEuclideanAligner(2, **config)


def test_failed_epoch_is_not_counted():
    from eeg.preprocessing.causal import OnlineEuclideanAligner

    align = OnlineEuclideanAligner(2)
    for x in (np.zeros((2, 0)), np.full((2, 3), np.nan)):
        with pytest.raises(ValueError):
            align.transform_and_update(x)
    assert align.n_seen == 0
