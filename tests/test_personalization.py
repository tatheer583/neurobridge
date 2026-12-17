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


def test_future_labels_are_used_only_for_evaluation():
    from models.evaluation.personalization import score_person

    rng = np.random.default_rng(163)
    codes = np.tile(np.arange(12), (35, 10, 1))
    y = np.isin(codes, [1, 8]).ravel().astype(int)
    records = [
        Recording(rng.normal(size=(len(y), 4)) + 2 * y[:, None], y.copy(), codes, np.full(35, 8))
        for _ in range(3)
    ]
    original = dict(score_person(records, 0))
    records[0].targets[15 * 120 :] = 1 - records[0].targets[15 * 120 :]
    assert original == dict(score_person(records, 0))
    assert len(original) == 14 and original[10, "blend", 15] == 20
