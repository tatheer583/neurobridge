import pytest

from models.evaluation.metrics import paired_wilcoxon_report


def test_rank_sign_with_zero_median():
    result = paired_wilcoxon_report([0] * 5, [-4, 0, 0, 0, 1])
    assert result["rank_biserial_r"] == pytest.approx(-1 / 3)


def test_invalid_pairs():
    for b in ([0], [0, float("nan")]):
        with pytest.raises(ValueError):
            paired_wilcoxon_report([0, 1], b)
