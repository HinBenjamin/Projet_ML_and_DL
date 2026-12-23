from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from amr.data.schemas import as_binary_labels, as_probabilities


def _validate_binary(
    y_true: Sequence[int] | np.ndarray, proba: Sequence[float] | np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    y = as_binary_labels(y_true, "y_true")
    p = as_probabilities(proba, "proba")
    if len(y) != len(p):
        raise ValueError("y_true and proba must be 1D arrays of the same length")
    return y, p


def binary_metrics(
    y_true: Sequence[int] | np.ndarray,
    proba: Sequence[float] | np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    y, p = _validate_binary(y_true, proba)
    pred = (p >= threshold).astype(int)
    # Counts, not only rates: a confusion matrix cannot be rebuilt from rates
    # alone without the class sizes, and every reader of a metric asks for it.
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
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
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
        "tp": float(tp),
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
