from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

MAX_REPORTED_UNKNOWN = 10


class StrictPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PredictRequest(StrictPayload):
    """Mutations present in one isolate, named as in the training schema."""

    features: list[str] = Field(default_factory=list)
    antibiotic: str | None = None


class ExplainRequest(PredictRequest):
    top_k: int = Field(default=10, ge=1, le=100)


class ModelInfo(StrictPayload):
    name: str
    version: int
    alias: str
    run_id: str
    family: str
    threshold: float
    calibration_method: str
    n_features: int


class PredictResponse(StrictPayload):
    probability: float
    label: int
    resistant: bool
    threshold: float
    n_features_present: int
    model: ModelInfo


class FeatureContribution(StrictPayload):
    feature: str
    value: int
    shap_value: float


class ExplainResponse(StrictPayload):
    probability: float
    label: int
    contributions: list[FeatureContribution]
    model: ModelInfo


class HealthResponse(StrictPayload):
    status: str
    model_version: int
    model_alias: str


def features_to_vector(
    features: Sequence[str], feature_schema: Sequence[str]
) -> np.ndarray:
    """Turn a sparse list of present mutations into the model's binary vector.

    An empty list is valid: an isolate with none of the tracked mutations.
    """
    counts = Counter(features)
    duplicates = sorted(name for name, count in counts.items() if count > 1)
    if duplicates:
        raise ValueError(f"Duplicate features: {duplicates[:MAX_REPORTED_UNKNOWN]}")

    positions = {name: index for index, name in enumerate(feature_schema)}
    unknown = sorted(name for name in features if name not in positions)
    if unknown:
        shown = unknown[:MAX_REPORTED_UNKNOWN]
        suffix = f" (+{len(unknown) - len(shown)} more)" if len(unknown) > len(shown) else ""
        raise ValueError(f"Unknown features: {shown}{suffix}")

    vector = np.zeros(len(feature_schema), dtype=float)
    for name in features:
        vector[positions[name]] = 1.0
    return vector


def features_to_frame(
    features: Sequence[str], feature_schema: Sequence[str]
) -> pd.DataFrame:
    """One-row frame with the schema's exact columns and order."""
    vector = features_to_vector(features, feature_schema)
    return pd.DataFrame([vector], columns=list(feature_schema))
