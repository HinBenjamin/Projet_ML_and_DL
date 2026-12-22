from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
from mlflow.pyfunc import PythonModel
from mlflow.tracking import MlflowClient

from amr.benchmark.candidate import Candidate, save_candidate
from amr.benchmark.cv import METRIC_NAMES, BenchmarkResult
from amr.config import AppConfig
from amr.registry.mlflow_utils import (
    config_hash,
    dataset_sha256,
    git_sha,
    split_sha256,
)


class CandidatePyfunc(PythonModel):
    """Pyfunc wrapper loading the candidate bundle from the run artifact."""

    def __init__(self) -> None:
        self._candidate: Candidate | None = None

    def load_context(self, context: Any) -> None:
        self._candidate = joblib.load(context.artifacts["candidate"])

    def predict(
        self,
        context: Any,
        model_input: pd.DataFrame,
        params: dict[str, Any] | None = None,
    ) -> np.ndarray:
        if self._candidate is None:
            raise RuntimeError("Candidate artifact was not loaded")
        return np.asarray(self._candidate.predict_proba(model_input), dtype=float)


def _lineage(
    config: AppConfig,
    *,
    config_hash_value: str | None = None,
    dataset_hash: str | None = None,
    split_hash: str | None = None,
) -> dict[str, str]:
    return {
        "git_sha": git_sha(),
        "config_hash": config_hash_value or config_hash(config),
        "dataset_sha256": dataset_hash or dataset_sha256(config),
        "split_sha256": split_hash or split_sha256(config),
    }


def log_benchmark(
    config: AppConfig,
    result: BenchmarkResult,
    *,
    config_path: str | Path,
) -> str:
    mlflow.set_experiment(config.registry.experiment_name)
    lineage = _lineage(config)
    winner_rows = result.summary[result.summary["family"] == result.winner]

    with mlflow.start_run() as parent_run:
        parent_id = parent_run.info.run_id
        mlflow.set_tags(
            {
                **lineage,
                "role": "benchmark",
                "winner": result.winner,
                "calibration_method": result.calibration_method,
            }
        )
        mlflow.log_params(
            {
                "n_splits": config.benchmark.n_splits,
                "inner_val_fraction": config.benchmark.inner_val_fraction,
                "seeds": ",".join(str(seed) for seed in config.benchmark.seeds),
                "final_seed": config.benchmark.final_seed,
                "families": ",".join(
                    sorted(str(family) for family in result.summary["family"].unique())
                ),
            }
        )
        mlflow.log_metrics(
            {
                f"{name}_mean": float(winner_rows[f"{name}_mean"].mean())
                for name in METRIC_NAMES
            }
        )
        if Path(config_path).is_file():
            mlflow.log_artifact(str(config_path), artifact_path="config")

        chosen = result.folds[
            result.folds["method"] == result.calibration_method
        ]
        for (family, seed), group in chosen.groupby(
            ["family", "seed"], sort=True
        ):
            with mlflow.start_run(nested=True):
                mlflow.set_tags(
                    {
                        **lineage,
                        "role": "child",
                        "family": str(family),
                        "seed": str(int(seed)),
                    }
                )
                mlflow.log_params(
                    {
                        "family": str(family),
                        "seed": int(seed),
                        "n_folds": int(group["fold"].nunique()),
                    }
                )
                fold_metrics: dict[str, float] = {}
                for row in group.itertuples(index=False):
                    fold = int(row.fold)
                    fold_metrics[f"fold_{fold}_threshold"] = float(row.threshold)
                    for name in METRIC_NAMES:
                        fold_metrics[f"fold_{fold}_{name}"] = float(
                            getattr(row, name)
                        )
                mlflow.log_metrics(fold_metrics)
                summary_row = result.summary[
                    (result.summary["family"] == family)
                    & (result.summary["seed"] == int(seed))
                ]
                if not summary_row.empty:
                    first = summary_row.iloc[0]
                    mlflow.log_metrics(
                        {
                            f"{name}_{suffix}": float(first[f"{name}_{suffix}"])
                            for name in METRIC_NAMES
                            for suffix in ("mean", "std")
                            if f"{name}_{suffix}" in first
                        }
                    )
    return parent_id


def log_candidate(
    config: AppConfig,
    candidate: Candidate,
    *,
    benchmark_run_id: str,
) -> tuple[str, int]:
    mlflow.set_experiment(config.registry.experiment_name)
    client = MlflowClient()
    lineage = {
        "git_sha": git_sha(),
        "config_hash": candidate.config_hash,
        "dataset_sha256": candidate.dataset_sha256,
        "split_sha256": candidate.split_sha256,
    }

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        model_path = save_candidate(candidate, tmp_dir / "model.joblib")
        schema_path = tmp_dir / "feature_schema.json"
        schema_path.write_text(json.dumps(candidate.feature_schema), encoding="utf-8")
        subgroups_path = tmp_dir / "subgroups.csv"
        candidate.subgroups.to_csv(subgroups_path, index=False)
        ci_path = tmp_dir / "test_ci.json"
        ci_path.write_text(
            json.dumps({key: list(value) for key, value in candidate.test_ci.items()}),
            encoding="utf-8",
        )
        shap_path = tmp_dir / "shap_global.csv"
        has_shap = not candidate.shap_global.empty
        if has_shap:
            candidate.shap_global.to_csv(shap_path, index=False)

        with mlflow.start_run() as run:
            run_id = run.info.run_id
            mlflow.set_tags(
                {
                    **lineage,
                    "role": "candidate",
                    "benchmark_run_id": benchmark_run_id,
                    "family": candidate.family,
                    "calibration_method": candidate.calibration_method,
                    "seed": str(candidate.seed),
                }
            )
            mlflow.log_params(
                {
                    "family": candidate.family,
                    "seed": candidate.seed,
                    "calibration_method": candidate.calibration_method,
                    "threshold": candidate.threshold,
                    "benchmark_run_id": benchmark_run_id,
                }
            )
            metrics: dict[str, float] = {}
            for split_name, values in (
                ("val", candidate.val_metrics),
                ("test", candidate.test_metrics),
            ):
                for key, value in values.items():
                    if key == "threshold":
                        continue
                    metrics[f"{split_name}_{key}"] = float(value)
            for key, (low, high) in candidate.test_ci.items():
                metrics[f"test_{key}_ci_low"] = float(low)
                metrics[f"test_{key}_ci_high"] = float(high)
            mlflow.log_metrics(metrics)

            mlflow.log_artifact(str(model_path))
            mlflow.log_artifact(str(schema_path))
            mlflow.log_artifact(str(subgroups_path))
            mlflow.log_artifact(str(ci_path))
            if has_shap:
                mlflow.log_artifact(str(shap_path))

            info = mlflow.pyfunc.log_model(
                name="model",
                python_model=CandidatePyfunc(),
                artifacts={"candidate": str(model_path)},
                registered_model_name=config.registry.model_name,
            )
            version = int(info.registered_model_version)
            client.set_registered_model_alias(
                config.registry.model_name, "staging", str(version)
            )
    return run_id, version
