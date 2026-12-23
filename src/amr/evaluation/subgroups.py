from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from amr.data.schemas import as_binary_labels, as_probabilities
from amr.evaluation.metrics import binary_metrics

COLUMNS = [
    "group",
    "n",
    "n_positive",
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "specificity",
    "f1",
    "roc_auc",
    "pr_auc",
    "brier",
    "threshold",
]


def subgroup_metrics(
    y_true: Sequence[int] | np.ndarray,
    proba: Sequence[float] | np.ndarray,
    groups: Sequence[object] | pd.Series,
    threshold: float,
    min_size: int = 30,
    min_per_class: int = 10,
) -> pd.DataFrame:
    y = as_binary_labels(y_true, "y_true")
    p = as_probabilities(proba, "proba")
    group_series = pd.Series(groups).reset_index(drop=True)
    if not len(y) == len(p) == len(group_series):
        raise ValueError("y_true, proba and groups must have the same length")

    rows: list[dict[str, object]] = []
    for group in sorted(group_series.unique().tolist(), key=str):
        mask = (group_series == group).to_numpy()
        y_g = y[mask]
        p_g = p[mask]
        # Per-class counts, not just rows: a lineage with 160 isolates and one
        # resistant case yields metrics that look catastrophic but mean nothing.
        n_positive = int(y_g.sum())
        if len(y_g) < min_size or min(n_positive, len(y_g) - n_positive) < min_per_class:
            continue
        metrics = binary_metrics(y_g, p_g, threshold=threshold)
        rows.append(
            {
                "group": group,
                "n": int(len(y_g)),
                "n_positive": n_positive,
                **metrics,
            }
        )
    if not rows:
        return pd.DataFrame(columns=COLUMNS)
    return pd.DataFrame(rows, columns=COLUMNS)
