"""inverse_frequency_weights and the class_weights option of train (task D1 exp03).

Run from the repo root:   python -m pytest tests/models/test_class_weights.py -v
"""

import pytest

torch = pytest.importorskip("torch")

from smi.models.model import inverse_frequency_weights


def test_power_one_is_inverse_frequency():
    weights = inverse_frequency_weights([300, 100], power=1.0)
    assert weights[1] / weights[0] == pytest.approx(3.0)


def test_power_half_is_inverse_square_root():
    weights = inverse_frequency_weights([400, 100], power=0.5)
    assert weights[1] / weights[0] == pytest.approx(2.0)


def test_mean_weight_over_examples_is_one():
    counts = [8720, 69, 1583]
    weights = inverse_frequency_weights(counts)
    assert sum(n * w for n, w in zip(counts, weights)) == pytest.approx(sum(counts))


def test_power_zero_is_no_weighting():
    assert inverse_frequency_weights([5, 50, 500], power=0.0) == pytest.approx([1.0, 1.0, 1.0])


def test_class_without_examples_raises():
    with pytest.raises(ValueError, match="at least one"):
        inverse_frequency_weights([10, 0])
