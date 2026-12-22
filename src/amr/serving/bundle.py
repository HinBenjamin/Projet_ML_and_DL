from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from amr.benchmark.candidate import Candidate, load_candidate
from amr.config import AppConfig
from amr.data.hashing import sha256_file, splits_hash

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


class DataMismatchError(BundleError):
    """The local data is not the data this model was trained on."""


def verify_bundle_data(config: AppConfig, bundle: ProductionBundle) -> list[str]:
    """Compare the local data against the fingerprints recorded at training.

    Data that is absent is not an error: an API container serves predictions
    without ever mounting the splits. Data that is *present and different* is,
    because that is the silent failure the fingerprints exist to catch -- splits
    regenerated with another seed look identical from the outside.

    The config hash is deliberately not compared: it covers the whole config
    file, so an edit to an unrelated model family would trip it.
    """
    problems: list[str] = []

    processed = Path(config.paths.processed)
    if processed.is_file():
        current = sha256_file(processed)
        if bundle.candidate.dataset_sha256 not in {"missing", current}:
            problems.append(
                f"dataset {processed} hashes to {current[:16]} but the model was "
                f"trained on {bundle.candidate.dataset_sha256[:16]}"
            )

    splits_dir = Path(config.paths.splits_dir)
    if splits_dir.is_dir() and any(splits_dir.glob("*.parquet")):
        current = splits_hash(splits_dir)
        if bundle.candidate.split_sha256 != current:
            problems.append(
                f"splits in {splits_dir} hash to {current[:16]} but the model was "
                f"trained on {bundle.candidate.split_sha256[:16]}"
            )
    return problems
