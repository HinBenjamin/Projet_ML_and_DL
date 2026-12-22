from __future__ import annotations

import math

import pytest

from amr.config import GateConfig
from amr.registry.gate import evaluate_gate


def _gate() -> GateConfig:
    return GateConfig(
        min_pr_auc_cv=0.90,
        max_brier_calibrated_cv=0.10,
        min_recall_cv=0.85,
    )


def _metrics(**overrides: float) -> dict[str, float]:
    base = {"pr_auc": 0.95, "brier": 0.02, "recall": 0.95}
    base.update(overrides)
    return base


def test_clearly_good_metrics_pass() -> None:
    result = evaluate_gate(_metrics(), _gate())
    assert result.passed
    assert result.failures == ()
    assert [check.name for check in result.checks] == ["pr_auc", "brier", "recall"]


def test_bounds_are_inclusive() -> None:
    result = evaluate_gate(_metrics(pr_auc=0.90, brier=0.10, recall=0.85), _gate())
    assert result.passed


def test_just_below_each_bound_fails() -> None:
    for metric, value in (("pr_auc", 0.8999), ("brier", 0.1001), ("recall", 0.8499)):
        result = evaluate_gate(_metrics(**{metric: value}), _gate())
        assert not result.passed, metric
        assert [check.name for check in result.failures] == [metric]


def test_failure_reason_names_metric_value_and_bound() -> None:
    result = evaluate_gate(_metrics(recall=0.50), _gate())
    reason = result.failures[0].reason
    assert "recall" in reason
    assert "0.5000" in reason
    assert "0.8500" in reason
    assert reason.startswith("FAIL")


def test_several_failures_are_all_reported() -> None:
    result = evaluate_gate(_metrics(pr_auc=0.1, brier=0.9, recall=0.1), _gate())
    assert not result.passed
    assert len(result.failures) == 3
    assert result.summary().count("FAIL") == 3


def test_nan_metric_never_passes() -> None:
    result = evaluate_gate(_metrics(pr_auc=math.nan), _gate())
    assert not result.passed
    assert [check.name for check in result.failures] == ["pr_auc"]


def test_missing_metric_raises() -> None:
    metrics = _metrics()
    del metrics["brier"]
    with pytest.raises(KeyError, match="brier"):
        evaluate_gate(metrics, _gate())
