from __future__ import annotations

from dataclasses import dataclass

from mlflow.tracking import MlflowClient

from amr.config import AppConfig
from amr.registry.gate import GateResult, evaluate_gate

# Gate metric -> metric logged on the benchmark run (cross-validated, train only).
CV_METRIC_SOURCES = {
    "pr_auc": "pr_auc_mean",
    "brier": "brier_mean",
    "recall": "recall_mean",
}


class PromotionError(RuntimeError):
    """A run cannot be considered for promotion at all."""


@dataclass(frozen=True)
class PromotionResult:
    promoted: bool
    version: int
    gate: GateResult
    benchmark_run_id: str


def _version_for_run(client: MlflowClient, model_name: str, run_id: str) -> int:
    versions = [
        version
        for version in client.search_model_versions(f"name='{model_name}'")
        if version.run_id == run_id
    ]
    if not versions:
        raise PromotionError(
            f"No version of model {model_name!r} was registered from run {run_id}"
        )
    return max(int(version.version) for version in versions)


def _cv_metrics(client: MlflowClient, benchmark_run_id: str) -> dict[str, float]:
    metrics = client.get_run(benchmark_run_id).data.metrics
    missing = [source for source in CV_METRIC_SOURCES.values() if source not in metrics]
    if missing:
        raise PromotionError(
            f"Benchmark run {benchmark_run_id} is missing CV metrics: {missing}"
        )
    return {name: float(metrics[source]) for name, source in CV_METRIC_SOURCES.items()}


def promote_candidate(
    run_id: str,
    config: AppConfig,
    *,
    client: MlflowClient | None = None,
    alias: str = "production",
) -> PromotionResult:
    """Move `alias` onto a candidate run's model version, if the gate passes.

    A refusal leaves every alias untouched, so the version currently serving
    stays in place. Earlier versions remain reachable by number either way.
    """
    client = client or MlflowClient()
    run = client.get_run(run_id)
    if run.data.tags.get("role") != "candidate":
        raise PromotionError(f"Run {run_id} is not tagged role=candidate")
    benchmark_run_id = run.data.tags.get("benchmark_run_id")
    if not benchmark_run_id:
        raise PromotionError(f"Run {run_id} has no benchmark_run_id tag")

    version = _version_for_run(client, config.registry.model_name, run_id)
    gate = evaluate_gate(_cv_metrics(client, benchmark_run_id), config.gate)
    if gate.passed:
        client.set_registered_model_alias(
            config.registry.model_name, alias, str(version)
        )
    return PromotionResult(
        promoted=gate.passed,
        version=version,
        gate=gate,
        benchmark_run_id=str(benchmark_run_id),
    )
