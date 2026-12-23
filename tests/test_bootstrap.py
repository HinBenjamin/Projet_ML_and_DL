import numpy as np
import pytest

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


def test_bootstrap_rejects_non_binary_labels():
    y = np.array([0, 2, 0, 2])
    proba = np.array([0.1, 0.9, 0.2, 0.8])
    with pytest.raises(ValueError):
        bootstrap_ci(y, proba, lambda yt, p: 0.5, n_resamples=10, seed=1)


def test_bootstrap_rejects_non_finite_metric_outputs():
    y = np.array([0, 1, 0, 1])
    proba = np.array([0.1, 0.9, 0.2, 0.8])
    with pytest.raises(ValueError):
        bootstrap_ci(y, proba, lambda yt, p: float("nan"), n_resamples=10, seed=1)


def test_bootstrap_skips_non_finite_draws():
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    proba = np.array([0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.4, 0.6])
    calls = {"n": 0}

    def flaky(yt, p):
        calls["n"] += 1
        if calls["n"] == 1:
            return float("nan")
        return binary_metrics(yt, p, 0.5)["f1"]

    lo, hi = bootstrap_ci(y, proba, flaky, n_resamples=20, seed=1)
    assert np.isfinite(lo) and np.isfinite(hi)


def test_bootstrap_raises_when_no_valid_resample():
    y = np.array([0, 1, 0, 1])
    proba = np.array([0.1, 0.9, 0.2, 0.8])
    with pytest.raises(ValueError):
        bootstrap_ci(
            y,
            proba,
            lambda yt, p: float("nan"),
            n_resamples=10,
            seed=1,
        )


def test_bootstrap_no_nan_with_small_sample():
    y = np.array([0, 1, 0, 1])
    proba = np.array([0.1, 0.9, 0.2, 0.8])
    fn = lambda yt, p: binary_metrics(yt, p, 0.5)["f1"]  # noqa: E731
    lo, hi = bootstrap_ci(y, proba, fn, n_resamples=100, seed=1)
    assert np.isfinite(lo) and np.isfinite(hi)
