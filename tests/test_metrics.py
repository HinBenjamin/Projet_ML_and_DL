import numpy as np
import pytest
from sklearn.metrics import f1_score

from amr.evaluation.metrics import best_threshold, binary_metrics


def test_binary_metrics_known_confusion_matrix():
    y = [1, 1, 0, 0, 0]
    proba = [0.9, 0.4, 0.7, 0.2, 0.1]  # seuil 0.5 -> pred [1, 0, 1, 0, 0]
    m = binary_metrics(y, proba, threshold=0.5)
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5)
    assert m["specificity"] == pytest.approx(2 / 3)
    assert m["accuracy"] == pytest.approx(0.6)
    assert m["f1"] == pytest.approx(0.5)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (1.0, 1.0, 1.0, 2.0)
    assert m["brier"] == pytest.approx(np.mean((np.array(proba) - np.array(y)) ** 2))
    assert set(m) == {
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
        "tn",
        "fp",
        "fn",
        "tp",
    }


def test_binary_metrics_perfect():
    y = [0, 1, 1, 0]
    proba = [0.01, 0.99, 0.98, 0.02]
    m = binary_metrics(y, proba)
    assert m["pr_auc"] == pytest.approx(1.0)
    assert m["recall"] == 1.0
    assert m["specificity"] == 1.0


def test_binary_metrics_single_class_raises():
    with pytest.raises(ValueError):
        binary_metrics([1, 1], [0.2, 0.8])


@pytest.mark.parametrize(
    ("y_bad", "proba"),
    [
        ([0.4, 1.2, 0.0], [0.2, 0.8, 0.5]),
        ([0, 1, 0, 1], [0.2, 0.8, 0.3, 1.5]),
    ],
)
def test_binary_metrics_rejects_invalid_inputs_before_cast(y_bad, proba):
    with pytest.raises(ValueError):
        binary_metrics(y_bad, proba)


def test_best_threshold_maximizes_f1():
    y = [0, 0, 1, 1]
    proba = [0.1, 0.2, 0.8, 0.9]
    thr = best_threshold(y, proba)
    assert f1_score(y, np.array(proba) >= thr) == pytest.approx(1.0)
