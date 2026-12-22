from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import mlflow
import mlflow.sklearn
import pytest
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression

from amr.config import AppConfig, load_config
from amr.registry.promote import PromotionError, promote_candidate

CONFIG_PATH = Path("configs/ciprofloxacin.yaml")
GOOD_CV = {"pr_auc_mean": 0.96, "brier_mean": 0.02, "recall_mean": 0.95}
BAD_CV = {"pr_auc_mean": 0.60, "brier_mean": 0.02, "recall_mean": 0.95}


@pytest.fixture(autouse=True)
def _isolated_mlflow(tmp_path: Path) -> Iterator[None]:
    old_tracking = mlflow.get_tracking_uri()
    old_registry = mlflow.get_registry_uri()
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    mlflow.create_experiment(
        load_config(CONFIG_PATH).registry.experiment_name,
        artifact_location=(tmp_path / "artifacts").as_uri(),
    )
    yield
    mlflow.set_tracking_uri(old_tracking)
    mlflow.set_registry_uri(old_registry)


def _config() -> AppConfig:
    return load_config(CONFIG_PATH)


def _log_candidate_run(
    config: AppConfig,
    cv_metrics: dict[str, float],
    *,
    role: str = "candidate",
    with_benchmark: bool = True,
    register: bool = True,
) -> str:
    mlflow.set_experiment(config.registry.experiment_name)
    benchmark_run_id = ""
    if with_benchmark:
        with mlflow.start_run() as benchmark_run:
            mlflow.set_tags({"role": "benchmark"})
            mlflow.log_metrics(cv_metrics)
            benchmark_run_id = benchmark_run.info.run_id

    with mlflow.start_run() as run:
        tags = {"role": role}
        if with_benchmark:
            tags["benchmark_run_id"] = benchmark_run_id
        mlflow.set_tags(tags)
        if register:
            model = LogisticRegression().fit([[0.0], [1.0]], [0, 1])
            mlflow.sklearn.log_model(
                model,
                name="model",
                registered_model_name=config.registry.model_name,
            )
        return run.info.run_id


def test_candidate_clearing_the_gate_moves_the_alias() -> None:
    config = _config()
    run_id = _log_candidate_run(config, GOOD_CV)

    result = promote_candidate(run_id, config)

    assert result.promoted
    assert result.gate.passed
    alias_version = MlflowClient().get_model_version_by_alias(
        config.registry.model_name, "production"
    )
    assert int(alias_version.version) == result.version


def test_failing_gate_refuses_and_leaves_alias_untouched() -> None:
    config = _config()
    run_id = _log_candidate_run(config, BAD_CV)

    result = promote_candidate(run_id, config)

    assert not result.promoted
    assert [check.name for check in result.gate.failures] == ["pr_auc"]
    with pytest.raises(MlflowException):
        MlflowClient().get_model_version_by_alias(
            config.registry.model_name, "production"
        )


def test_failing_gate_does_not_displace_the_version_already_in_production() -> None:
    config = _config()
    good_run = _log_candidate_run(config, GOOD_CV)
    promoted = promote_candidate(good_run, config)

    bad_run = _log_candidate_run(config, BAD_CV)
    refused = promote_candidate(bad_run, config)

    assert not refused.promoted
    client = MlflowClient()
    still_serving = client.get_model_version_by_alias(
        config.registry.model_name, "production"
    )
    assert int(still_serving.version) == promoted.version
    # The refused version stays registered and reachable by number.
    assert client.get_model_version(
        config.registry.model_name, str(refused.version)
    ).run_id == bad_run


def test_promoting_a_second_candidate_keeps_the_previous_version_reachable() -> None:
    config = _config()
    first = promote_candidate(_log_candidate_run(config, GOOD_CV), config)
    second = promote_candidate(_log_candidate_run(config, GOOD_CV), config)

    assert second.version != first.version
    client = MlflowClient()
    assert int(
        client.get_model_version_by_alias(
            config.registry.model_name, "production"
        ).version
    ) == second.version
    assert client.get_model_version(
        config.registry.model_name, str(first.version)
    ) is not None


def test_run_without_candidate_role_is_refused() -> None:
    config = _config()
    run_id = _log_candidate_run(config, GOOD_CV, role="child")
    with pytest.raises(PromotionError, match="role=candidate"):
        promote_candidate(run_id, config)


def test_run_without_benchmark_tag_is_refused() -> None:
    config = _config()
    run_id = _log_candidate_run(config, GOOD_CV, with_benchmark=False)
    with pytest.raises(PromotionError, match="benchmark_run_id"):
        promote_candidate(run_id, config)


def test_unregistered_run_is_refused() -> None:
    config = _config()
    run_id = _log_candidate_run(config, GOOD_CV, register=False)
    with pytest.raises(PromotionError, match="No version"):
        promote_candidate(run_id, config)


def test_benchmark_run_missing_cv_metrics_is_refused() -> None:
    config = _config()
    run_id = _log_candidate_run(config, {"pr_auc_mean": 0.96})
    with pytest.raises(PromotionError, match="missing CV metrics"):
        promote_candidate(run_id, config)
