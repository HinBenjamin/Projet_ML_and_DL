from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from amr.serving.schemas import (
    ExplainRequest,
    PredictRequest,
    features_to_frame,
    features_to_vector,
)

SCHEMA = ["SNP_gyrA_Ser83Leu", "SNP_parC_Ser80Ile", "cluster_1", "cluster_2"]


def test_present_features_land_on_their_own_positions() -> None:
    vector = features_to_vector(["cluster_2", "SNP_gyrA_Ser83Leu"], SCHEMA)
    assert vector.tolist() == [1.0, 0.0, 0.0, 1.0]


def test_empty_feature_list_is_a_valid_all_zero_isolate() -> None:
    vector = features_to_vector([], SCHEMA)
    assert vector.tolist() == [0.0] * 4
    assert vector.dtype == np.float64


def test_unknown_feature_is_rejected_and_named() -> None:
    with pytest.raises(ValueError, match="Unknown features"):
        features_to_vector(["SNP_gyrA_Ser83Leu", "SNP_invented_X1Y"], SCHEMA)


def test_many_unknown_features_are_summarised_not_dumped() -> None:
    with pytest.raises(ValueError) as excinfo:
        features_to_vector([f"junk_{i}" for i in range(40)], SCHEMA)
    message = str(excinfo.value)
    assert "junk_0" in message
    assert "+30 more" in message


def test_duplicate_feature_is_rejected() -> None:
    with pytest.raises(ValueError, match="Duplicate features"):
        features_to_vector(["cluster_1", "cluster_1"], SCHEMA)


def test_frame_keeps_schema_column_order() -> None:
    frame = features_to_frame(["cluster_1"], SCHEMA)
    assert list(frame.columns) == SCHEMA
    assert len(frame) == 1


def test_request_rejects_unexpected_fields() -> None:
    with pytest.raises(ValidationError):
        PredictRequest(features=[], antibiotic="ciprofloxacin", oops=1)  # type: ignore[call-arg]


def test_explain_request_bounds_top_k() -> None:
    assert ExplainRequest(features=[]).top_k == 10
    with pytest.raises(ValidationError):
        ExplainRequest(features=[], top_k=0)
