from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from amr.monitoring.drift import (
    DriftInputError,
    compute_drift,
    ks_statistic,
    psi_binary,
    reference_rates_from_frame,
)

REFERENCE = {"SNP_gyrA_Ser83Leu": 0.30, "SNP_parC_Ser80Ile": 0.20, "cluster_1": 0.50}


def _records(monitored: list[list[str]], probability: float = 0.4) -> list[dict[str, Any]]:
    return [
        {"monitored_features": features, "probability": probability}
        for features in monitored
    ]


def test_psi_is_zero_when_prevalences_match() -> None:
    assert psi_binary(0.3, 0.3) == pytest.approx(0.0, abs=1e-12)
    assert psi_binary(0.0, 0.0) == pytest.approx(0.0, abs=1e-12)
    assert psi_binary(1.0, 1.0) == pytest.approx(0.0, abs=1e-12)


def test_psi_grows_with_the_gap() -> None:
    small = psi_binary(0.30, 0.33)
    large = psi_binary(0.30, 0.60)
    assert small < large
    assert large > 0.2


def test_psi_is_symmetric_in_its_two_rates() -> None:
    assert psi_binary(0.2, 0.5) == pytest.approx(psi_binary(0.5, 0.2))


def test_psi_stays_finite_when_a_mutation_disappears() -> None:
    value = psi_binary(0.4, 0.0)
    assert np.isfinite(value)
    assert value > 0.2


def test_psi_rejects_values_outside_zero_one() -> None:
    with pytest.raises(ValueError, match="cur_rate"):
        psi_binary(0.3, 1.4)
    with pytest.raises(ValueError, match="ref_rate"):
        psi_binary(-0.1, 0.3)


def test_ks_is_zero_on_identical_samples() -> None:
    sample = [0.1, 0.2, 0.3, 0.4, 0.5]
    statistic, p_value = ks_statistic(sample, sample)
    assert statistic == pytest.approx(0.0)
    assert p_value > 0.05


def test_ks_detects_a_shifted_distribution() -> None:
    rng = np.random.default_rng(0)
    statistic, p_value = ks_statistic(rng.uniform(0, 0.4, 300), rng.uniform(0.6, 1, 300))
    assert statistic == pytest.approx(1.0)
    assert p_value < 0.05


def test_ks_refuses_an_empty_side() -> None:
    with pytest.raises(DriftInputError, match="non-empty"):
        ks_statistic([], [0.1, 0.2])


def test_compute_drift_flags_nothing_when_served_matches_training() -> None:
    # 10 isolates reproducing the reference prevalences exactly.
    monitored = [["SNP_gyrA_Ser83Leu", "cluster_1"]] * 3
    monitored += [["SNP_parC_Ser80Ile", "cluster_1"]] * 2
    monitored += [["cluster_1"]] * 0 + [[]] * 5
    report = compute_drift(REFERENCE, _records(monitored), psi_threshold=0.2)
    assert report.n_records == 10
    assert report.n_monitored == 3
    assert not report.alert
    assert report.drifted_features == []


def test_compute_drift_flags_a_mutation_that_took_over() -> None:
    monitored = [["SNP_gyrA_Ser83Leu"]] * 10
    report = compute_drift(REFERENCE, _records(monitored), psi_threshold=0.2)
    assert report.alert
    assert "SNP_gyrA_Ser83Leu" in report.drifted_features
    row = report.features.set_index("feature").loc["SNP_gyrA_Ser83Leu"]
    assert row["current_rate"] == pytest.approx(1.0)
    assert row["reference_rate"] == pytest.approx(0.30)


def test_features_are_sorted_by_decreasing_psi() -> None:
    report = compute_drift(
        REFERENCE, _records([["SNP_gyrA_Ser83Leu"]] * 10), psi_threshold=0.2
    )
    values = report.features["psi"].tolist()
    assert values == sorted(values, reverse=True)
    assert list(report.features.columns) == [
        "feature",
        "reference_rate",
        "current_rate",
        "psi",
        "drifted",
    ]


def test_unmonitored_mutations_in_the_log_are_ignored() -> None:
    records = _records([["SNP_gyrA_Ser83Leu", "some_other_gene"]] * 10)
    report = compute_drift(REFERENCE, records, psi_threshold=0.2)
    assert set(report.features["feature"]) == set(REFERENCE)


def test_compute_drift_refuses_an_empty_log() -> None:
    with pytest.raises(DriftInputError, match="No prediction records"):
        compute_drift(REFERENCE, [], psi_threshold=0.2)


def test_compute_drift_refuses_an_empty_reference() -> None:
    with pytest.raises(DriftInputError, match="No reference prevalences"):
        compute_drift({}, _records([[]]), psi_threshold=0.2)


def test_score_drift_alone_raises_the_alert() -> None:
    # Prevalences match the reference, but every score sits at the top.
    monitored = [["SNP_gyrA_Ser83Leu", "cluster_1"]] * 3
    monitored += [["SNP_parC_Ser80Ile", "cluster_1"]] * 2 + [[]] * 5
    report = compute_drift(
        REFERENCE,
        _records(monitored, probability=0.99),
        psi_threshold=0.2,
        reference_scores=np.linspace(0.0, 0.3, 50),
    )
    assert report.drifted_features == []
    assert report.score_ks == pytest.approx(1.0)
    assert report.alert


def test_reference_rates_come_from_the_training_frame() -> None:
    X = pd.DataFrame({"a": [1, 1, 0, 0], "b": [0, 0, 0, 1], "c": [1, 1, 1, 1]})
    assert reference_rates_from_frame(X, ["a", "b"]) == {"a": 0.5, "b": 0.25}


def test_reference_rates_refuse_an_unknown_feature() -> None:
    X = pd.DataFrame({"a": [1, 0]})
    with pytest.raises(DriftInputError, match="absent from the reference"):
        reference_rates_from_frame(X, ["a", "ghost"])


def test_reference_rates_refuse_an_empty_frame() -> None:
    with pytest.raises(DriftInputError, match="empty"):
        reference_rates_from_frame(pd.DataFrame({"a": []}), ["a"])


def test_records_predating_drift_monitoring_are_not_counted_as_empty() -> None:
    # Old-format lines carry `features`, not `monitored_features`.
    legacy = [{"features": ["SNP_gyrA_Ser83Leu"], "probability": 0.4}] * 20
    fresh = _records([["SNP_gyrA_Ser83Leu", "cluster_1"]] * 3)
    fresh += _records([["SNP_parC_Ser80Ile", "cluster_1"]] * 2 + [[]] * 5)
    report = compute_drift(REFERENCE, legacy + fresh, psi_threshold=0.2)
    assert report.n_records == 30
    assert report.n_usable == 10
    assert not report.alert, "legacy lines must not invent drift"


def test_a_log_made_only_of_legacy_records_is_refused() -> None:
    legacy = [{"features": ["SNP_gyrA_Ser83Leu"], "probability": 0.4}] * 5
    with pytest.raises(DriftInputError, match="predate drift monitoring"):
        compute_drift(REFERENCE, legacy, psi_threshold=0.2)
