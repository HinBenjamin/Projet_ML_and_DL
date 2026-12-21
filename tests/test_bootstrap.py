import numpy as np

from amr.evaluation.bootstrap import bootstrap_ci
from amr.evaluation.metrics import binary_metrics


def _sample():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    y[:10] = 1
    proba = np.clip(0.2 + 0.6 * y + rng.normal(0, 0.1, 400), 0, 1)
    return y, proba


def test_bootstrap_ci_is_reproducible_and_ordered():
    y, proba = _sample()
    fn = lambda yt, p: binary_metrics(yt, p, 0.5)["recall"]  # noqa: E731
    ci1 = bootstrap_ci(y, proba, fn, n_resamples=200, seed=42)
    ci2 = bootstrap_ci(y, proba, fn, n_resamples=200, seed=42)
    assert ci1 == ci2
    assert 0.0 <= ci1[0] <= ci1[1] <= 1.0


def test_bootstrap_no_nan_with_small_sample():
    y = np.array([0, 1, 0, 1])
    proba = np.array([0.1, 0.9, 0.2, 0.8])
    fn = lambda yt, p: binary_metrics(yt, p, 0.5)["f1"]  # noqa: E731
    lo, hi = bootstrap_ci(y, proba, fn, n_resamples=100, seed=1)
    assert np.isfinite(lo) and np.isfinite(hi)
