import numpy as np
import pytest

from eeg.data.bnci008 import cohort_files, ordered_events, pulse_starts


def test_onsets():
    assert pulse_starts([2, 2, 0, 2, 0, 3, 3]).tolist() == [0, 3, 5]
    for bad in ([2, 3], [-1], [13], [np.nan], []):
        with pytest.raises(ValueError):
            pulse_starts(bad)


def test_incomplete_cache(tmp_path):
    folder = tmp_path / "008-2014"
    folder.mkdir()
    (folder / "A01.mat").touch()
    with pytest.raises(ValueError, match="A08"):
        cohort_files(tmp_path)


def test_sequence_integrity():
    stim = np.zeros(4200 * 64)
    stim[::64] = np.tile(np.arange(1, 13), 350)
    trials = 1 + np.arange(35) * 120 * 64
    starts, codes = ordered_events(stim, trials)
    assert starts.size == 4200 and codes.shape == (35, 10, 12)
    with pytest.raises(ValueError, match="aligned"):
        ordered_events(stim, trials + 1)
    stim[0] = 2
    with pytest.raises(ValueError, match="twelve"):
        ordered_events(stim, trials)


def test_row_first():
    from eeg.data.bnci008 import target_positions

    codes = np.array([[np.arange(12), np.arange(11, -1, -1)]])
    labels = 1 + np.isin(codes, [2, 11]).astype(int)
    assert target_positions(codes, labels).item() == 17
    labels[0, 1, 0] = 1
    with pytest.raises(ValueError, match="constant"):
        target_positions(codes, labels)


def test_response_cutoff():
    from eeg.data.bnci008 import flash_features

    x = np.random.default_rng(6).normal(size=(500, 8))
    starts = np.array([0, 64])
    before = flash_features(x, starts)
    x[256:] += 1000
    np.testing.assert_array_equal(before, flash_features(x, starts))
    with pytest.raises(ValueError, match="truncated"):
        flash_features(x[:255], starts)


def test_subject_rotation():
    from models.evaluation.replay import folds

    splits = list(folds(8))
    assert sorted(v for _, v, _ in splits) == list(range(8))
    for train, val, test in splits:
        assert len(train) == 6 and len(set(train + [val, test])) == 8


def test_posterior_invariants():
    from models.evaluation.replay import posteriors

    codes = np.tile(np.arange(12), (2, 4, 1))
    scores = np.random.default_rng(1).normal(size=codes.shape)
    p = posteriors(codes, scores)
    np.testing.assert_allclose(posteriors(codes, scores + 5), p)
    np.testing.assert_allclose(posteriors(codes[:, :2], scores[:, :2]), p[:, :2])
    np.testing.assert_allclose(posteriors(codes[:, :, ::-1], scores[:, :, ::-1]), p)
    np.testing.assert_allclose(p.sum(axis=-1), 1)


def test_stop_decisions():
    from models.evaluation.replay import decisions, summarize

    p = np.array([[[0.99, 0.01], [0.1, 0.9], [0.99, 0.01]], [[0.99, 0.01], [0.6, 0.4], [0.5, 0.5]]])
    a, k = decisions(p, 3, 0.85, True)
    assert a.tolist() == [1, -1] and k.tolist() == [2, 3]
    assert decisions(p, 3, 0.85)[0].tolist() == [1, 0]
    stats = summarize(np.array([1, 0]), a, k)
    assert stats["coverage"] == stats["correct_per_attempt"] == 0.5
    assert stats["mean_sequences"] == 2.5
    assert summarize(np.array([1, 0]), *decisions(p, 3, 1, True))["error_if_answered"] is None


def test_synthetic_folds():
    from eeg.data.bnci008 import Recording
    from models.evaluation.replay import aggregate, evaluate

    codes = np.tile(np.arange(12), (4, 10, 1))
    y = np.isin(codes, [1, 8]).ravel().astype(int)
    rng = np.random.default_rng(3)
    records = [
        Recording(rng.normal(size=(len(y), 3)) + y[:, None], y, codes, np.full(4, 8)) for _ in range(3)
    ]
    rows = list(evaluate(records))
    result = aggregate(rows)
    assert len(result) == 18 and (result.people == 3).all()
    assert (result.correct + result.wrong + result.declined == 12).all()
    with pytest.raises(ValueError, match="Duplicate"):
        aggregate(rows + rows[:1])
