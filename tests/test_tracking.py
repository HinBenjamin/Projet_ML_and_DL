from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression

import amr.registry.tracking as tracking_module
from amr.benchmark import BenchmarkResult, Candidate
from amr.benchmark.cv import METRIC_NAMES
from amr.config import AppConfig, load_config
from amr.evaluation.calibration import ProbabilityCalibrator
from amr.registry import log_benchmark, log_candidate
from amr.registry.mlflow_utils import config_hash

CONFIG_PATH = Path("configs/ciprofloxacin.yaml")


@pytest.fixture(autouse=True)
def _isolated_mlflow(tmp_path: Path) -> Iterator[None]:
    old_tracking = mlflow.get_tracking_uri()
    old_registry = mlflow.get_registry_uri()
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    experiment_name = load_config(CONFIG_PATH).registry.experiment_name
    mlflow.create_experiment(
        experiment_name,
        artifact_location=(tmp_path / "artifacts").as_uri(),
    )
    yield
    mlflow.set_tracking_uri(old_tracking)
    mlflow.set_registry_uri(old_registry)


def _config() -> AppConfig:
    return load_config(CONFIG_PATH)


def _benchmark_result() -> BenchmarkResult:
    rows: list[dict[str, object]] = []
    for family, seeds in (("lasso", [42]), ("random_forest", [1, 2])):
        for seed in seeds:
            for fold in range(2):
                for method in ("sigmoid", "isotonic"):
                    rows.append(
                        {
                            "family": family,
                            "seed": seed,
                            "fold": fold,
                            "method": method,
                            "threshold": 0.5,
                            **{name: 0.8 for name in METRIC_NAMES},
                        }
                    )
    summary_rows: list[dict[str, object]] = []
    for family, seed in (("lasso", 42), ("random_forest", 1), ("random_forest", 2)):
        row: dict[str, object] = {"family": family, "seed": seed, "n_folds": 2}
        for name in METRIC_NAMES:
            row[f"{name}_mean"] = 0.8 if family == "lasso" else 0.7
            row[f"{name}_std"] = 0.01
        summary_rows.append(row)
    return BenchmarkResult(
        folds=pd.DataFrame(rows),
        summary=pd.DataFrame(summary_rows),
        winner="lasso",
        calibration_method="sigmoid",
    )


def _candidate(config: AppConfig, *, threshold: float = 0.5) -> Candidate:
    X = pd.DataFrame({"f0": [0, 1, 0, 1, 0, 1], "f1": [0, 0, 1, 1, 0, 0]})
    y = np.array([0, 1, 0, 1, 0, 1])
    model = LogisticRegression(max_iter=1000).fit(X, y)
    raw = model.predict_proba(X)[:, 1]
    calibrator = ProbabilityCalibrator("sigmoid").fit(raw, y)
    return Candidate(
        family="lasso",
        seed=42,
        calibration_method="sigmoid",
        model=model,
        calibrator=calibrator,
        threshold=threshold,
        feature_schema=["f0", "f1"],
        val_metrics={"pr_auc": 0.90, "threshold": threshold},
        test_metrics={"pr_auc": 0.85, "threshold": threshold},
        test_ci={"pr_auc": (0.70, 0.95)},
        subgroups=pd.DataFrame({"group": ["g1"], "n": [30]}),
        shap_global=pd.DataFrame({"feature": ["f0", "f1"], "mean_abs_shap": [0.2, 0.1]}),
        config_hash=config_hash(config),
        dataset_sha256="d" * 64,
        split_sha256="s" * 64,
    )


def _lineage_patch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tracking_module, "git_sha", lambda: "abc123")
    monkeypatch.setattr(tracking_module, "dataset_sha256", lambda config: "d" * 64)
    monkeypatch.setattr(tracking_module, "split_sha256", lambda config: "s" * 64)


def test_log_benchmark_creates_parent_and_child_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _lineage_patch(monkeypatch)
    config = _config()
    config_path = tmp_path / "config.yaml"
    config_path.write_text("dataset: ciprofloxacin\n", encoding="utf-8")
    result = _benchmark_result()

    parent_id = log_benchmark(config, result, config_path=config_path)
    client = MlflowClient()
    parent = client.get_run(parent_id)
    assert parent.data.tags["role"] == "benchmark"
    assert parent.data.tags["winner"] == "lasso"
    assert parent.data.tags["calibration_method"] == "sigmoid"
    assert parent.data.tags["git_sha"] == "abc123"
    assert parent.data.tags["config_hash"] == config_hash(config)
    assert parent.data.tags["dataset_sha256"] == "d" * 64
    assert parent.data.tags["split_sha256"] == "s" * 64
    assert parent.data.params["n_splits"] == str(config.benchmark.n_splits)
    assert parent.data.metrics["pr_auc_mean"] == pytest.approx(0.8)
    artifacts = [a.path for a in client.list_artifacts(parent_id, "config")]
    assert "config/config.yaml" in artifacts

    experiment = mlflow.get_experiment_by_name(config.registry.experiment_name)
    assert experiment is not None
    runs = client.search_runs([experiment.experiment_id])
    assert len(runs) == 4
    children = [run for run in runs if run.data.tags.get("role") == "child"]
    assert len(children) == 3
    lasso_child = next(
        run for run in children if run.data.tags["family"] == "lasso"
    )
    assert lasso_child.data.tags["seed"] == "42"
    assert lasso_child.data.params["n_folds"] == "2"
    assert lasso_child.data.metrics["fold_0_pr_auc"] == pytest.approx(0.8)
    assert lasso_child.data.metrics["fold_1_threshold"] == pytest.approx(0.5)
    assert lasso_child.data.metrics["pr_auc_mean"] == pytest.approx(0.8)
    assert lasso_child.data.metrics["pr_auc_std"] == pytest.approx(0.01)


def test_log_candidate_registers_versions_and_staging_alias(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _lineage_patch(monkeypatch)
    config = _config()
    model_name = config.registry.model_name
    client = MlflowClient()

    benchmark_id = log_benchmark(
        config, _benchmark_result(), config_path=CONFIG_PATH
    )
    first = _candidate(config, threshold=0.4)
    first_run_id, first_version = log_candidate(
        config, first, benchmark_run_id=benchmark_id
    )
    assert first_version == 1

    versions = client.search_model_versions(f"name='{model_name}'")
    assert {int(version.version) for version in versions} == {1}
    staged = client.get_model_version_by_alias(model_name, "staging")
    assert int(staged.version) == 1
    with pytest.raises(MlflowException):
        client.get_model_version_by_alias(model_name, "production")

    run = client.get_run(first_run_id)
    assert run.data.tags["role"] == "candidate"
    assert run.data.tags["benchmark_run_id"] == benchmark_id
    assert run.data.tags["family"] == "lasso"
    assert run.data.tags["config_hash"] == first.config_hash
    assert run.data.tags["dataset_sha256"] == first.dataset_sha256
    assert run.data.tags["split_sha256"] == first.split_sha256
    assert run.data.params["threshold"] == "0.4"
    assert run.data.metrics["val_pr_auc"] == pytest.approx(0.90)
    assert run.data.metrics["test_pr_auc"] == pytest.approx(0.85)
    assert run.data.metrics["test_pr_auc_ci_low"] == pytest.approx(0.70)
    artifact_names = {artifact.path for artifact in client.list_artifacts(first_run_id)}
    assert {
        "model.joblib",
        "feature_schema.json",
        "subgroups.csv",
        "shap_global.csv",
        "test_ci.json",
    } <= artifact_names

    sample = pd.DataFrame({"f0": [0, 1, 1, 0], "f1": [0, 0, 1, 1]})
    loaded = mlflow.pyfunc.load_model(f"runs:/{first_run_id}/model")
    predictions = np.asarray(loaded.predict(sample), dtype=float).ravel()
    assert np.allclose(predictions, first.predict_proba(sample))

    second = _candidate(config, threshold=0.6)
    second_run_id, second_version = log_candidate(
        config, second, benchmark_run_id=benchmark_id
    )
    assert second_version == 2
    assert second_run_id != first_run_id
    versions = client.search_model_versions(f"name='{model_name}'")
    assert {int(version.version) for version in versions} == {1, 2}
    staged = client.get_model_version_by_alias(model_name, "staging")
    assert int(staged.version) == 2
    assert staged.run_id == second_run_id
    with pytest.raises(MlflowException):
        client.get_model_version_by_alias(model_name, "production")
