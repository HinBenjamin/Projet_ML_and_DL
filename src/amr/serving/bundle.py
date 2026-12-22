from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from amr.benchmark.candidate import Candidate, load_candidate
from amr.config import AppConfig

CANDIDATE_ARTIFACT = "model.joblib"


class BundleError(RuntimeError):
    """No usable production model could be loaded."""


@dataclass(frozen=True)
class ProductionBundle:
    candidate: Candidate
    model_name: str
    version: int
    alias: str
    run_id: str

    @property
    def feature_schema(self) -> list[str]:
        return self.candidate.feature_schema

    @property
    def threshold(self) -> float:
        return self.candidate.threshold


def load_production_bundle(
    config: AppConfig,
    *,
    alias: str = "production",
    client: MlflowClient | None = None,
) -> ProductionBundle:
    """Load the model version the given alias points at, with its calibrator."""
    client = client or MlflowClient()
    model_name = config.registry.model_name
    try:
        version = client.get_model_version_by_alias(model_name, alias)
    except MlflowException as exc:
        raise BundleError(
            f"No version of model {model_name!r} carries the alias {alias!r}. "
            f"Run `amr promote` first."
        ) from exc

    run_id = version.run_id
    if not run_id:
        raise BundleError(
            f"Version {version.version} of {model_name!r} has no source run, "
            f"so its calibrator and threshold cannot be recovered"
        )

    with tempfile.TemporaryDirectory() as tmp:
        try:
            local_path = client.download_artifacts(run_id, CANDIDATE_ARTIFACT, tmp)
        except (MlflowException, OSError) as exc:
            raise BundleError(
                f"Run {run_id} has no {CANDIDATE_ARTIFACT} artifact"
            ) from exc
        candidate = load_candidate(Path(local_path))

    return ProductionBundle(
        candidate=candidate,
        model_name=model_name,
        version=int(version.version),
        alias=alias,
        run_id=str(run_id),
    )


def monitored_features(bundle: ProductionBundle, top_n: int) -> list[str]:
    """The mutations drift is tracked on: the model's strongest SHAP features."""
    shap_global = bundle.candidate.shap_global
    if shap_global.empty or "feature" not in shap_global.columns:
        return []
    return [str(name) for name in shap_global["feature"].head(top_n)]
