import numpy as np
import pytest

from crashhunter.eval.bootstrap import bootstrap_ci


@pytest.mark.parametrize("values", [[True], [0.1] * 7, [False] * 10])
def test_constant(values):
    assert bootstrap_ci(values) == (values[0],) * 3


def test_repeatable():
    values = [0.1, 0.2, 0.7, 0.8]
    result = bootstrap_ci(values, seed=42)
    assert result == bootstrap_ci(values, seed=42)
    mean, low, high = result
    assert low <= mean <= high
    assert mean == pytest.approx(np.mean(values))


def test_bernoulli():
    sample = np.random.default_rng(42).random(4000) < 0.4
    _, low, high = bootstrap_ci(sample)
    assert low <= 0.4 <= high
    _, small_low, small_high = bootstrap_ci(sample[:100])
    assert high - low < small_high - small_low
