"""Scenario-level percentile bootstrap."""

import numpy as np


def bootstrap_ci(values, n_resamples=1000, ci=0.95, seed=0):
    """Return the sample mean and central percentile interval for the mean."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty vector of finite values")
    if n_resamples < 1 or not 0 < ci < 1:
        raise ValueError("Expected positive resample count and confidence between zero and one")
    if np.all(x == x[0]):
        return (float(x[0]),) * 3
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_resamples, x.size)).mean(axis=1)
    tail = (1 - ci) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return float(x.mean()), float(low), float(high)
