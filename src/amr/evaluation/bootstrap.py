from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from amr.data.schemas import as_binary_labels, as_probabilities


def bootstrap_ci(
    y_true: Sequence[int] | np.ndarray,
    proba: Sequence[float] | np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    y = as_binary_labels(y_true, "y_true")
    p = as_probabilities(proba, "proba")
    if len(y) != len(p):
        raise ValueError("y_true and proba must have the same length")
    if n_resamples < 1:
        raise ValueError("n_resamples must be >= 1")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")

    rng = np.random.default_rng(seed)
    n = len(y)
    values: list[float] = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, n)
        y_boot = y[idx]
        if len(np.unique(y_boot)) < 2:
            continue
        value = float(metric_fn(y_boot, p[idx]))
        if not np.isfinite(value):
            continue
        values.append(value)

    if not values:
        raise ValueError(
            "No valid bootstrap resample (all draws had a single class or a non-finite metric)"
        )
    lo, hi = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)
