from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _validate_binary(
    y_true: Sequence[int] | np.ndarray, proba: Sequence[float] | np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(proba, dtype=float)
    if y.ndim != 1 or p.ndim != 1 or len(y) != len(p):
        raise ValueError("y_true and proba must be 1D arrays of the same length")
    if len(y) == 0:
        raise ValueError("y_true and proba must not be empty")
    if not set(np.unique(y)) <= {0, 1}:
        raise ValueError("y_true must contain only binary values (0 or 1)")
    if len(np.unique(y)) < 2:
        raise ValueError("y_true must contain both classes")
    return y, p


def binary_metrics(
    y_true: Sequence[int] | np.ndarray,
    proba: Sequence[float] | np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    y, p = _validate_binary(y_true, proba)
    pred = (p >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(recall_score(y, pred, pos_label=0, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "threshold": float(threshold),
    }


def best_threshold(
    y_true: Sequence[int] | np.ndarray,
    proba: Sequence[float] | np.ndarray,
) -> float:
    y, p = _validate_binary(y_true, proba)
    prec, rec, thr = precision_recall_curve(y, p)
    if len(thr) == 0:
        return 0.5
    scores = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    # precision_recall_curve has one more point than thresholds; align on thresholds.
    best_idx = int(np.argmax(scores[:-1]))
    return float(thr[best_idx])
