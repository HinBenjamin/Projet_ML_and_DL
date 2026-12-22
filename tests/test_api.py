from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

import amr.serving.app as app_module
from amr.benchmark.candidate import Candidate
from amr.config import AppConfig, load_config
from amr.evaluation.calibration import ProbabilityCalibrator
from amr.monitoring.prediction_log import read_predictions
from amr.serving.app import create_app
from amr.serving.bundle import BundleError, DataMismatchError, ProductionBundle

CONFIG_PATH = Path("configs/ciprofloxacin.yaml")
SCHEMA = ["f0", "f1", "f2"]


def _config(tmp_path: Path) -> AppConfig:
    data = load_config(CONFIG_PATH).model_dump()
    data["paths"]["predictions_log"] = str(tmp_path / "logs" / "predictions.jsonl")
    data["paths"]["splits_dir"] = str(tmp_path / "absent_splits")
    # Absent data: verify_bundle_data has nothing to compare, which is the
    # deployed case where only the registry is mounted.
    data["paths"]["processed"] = str(tmp_path / "absent.parquet")
    return AppConfig.model_validate(data)


def _candidate() -> Candidate:
    X = pd.DataFrame(
        {
            "f0": [0, 1, 0, 1, 0, 1, 1, 0],
            "f1": [0, 1, 1, 1, 0, 0, 1, 0],
            "f2": [0, 0, 1, 0, 1, 1, 0, 1],
        }
    )
    y = np.array([0, 1, 1, 1, 0, 1, 1, 0])
    model = LogisticRegression(max_iter=1000).fit(X, y)
    calibrator = ProbabilityCalibrator("sigmoid").fit(model.predict_proba(X)[:, 1], y)
    return Candidate(
        family="lasso",
        seed=42,
        calibration_method="sigmoid",
        model=model,
        calibrator=calibrator,
        threshold=0.5,
        feature_schema=list(SCHEMA),
        val_metrics={"pr_auc": 0.9},
        test_metrics={"pr_auc": 0.88},
        test_ci={"pr_auc": (0.8, 0.95)},
        subgroups=pd.DataFrame({"group": ["g1"], "n": [40]}),
        shap_global=pd.DataFrame({"feature": SCHEMA, "mean_abs_shap": [0.3, 0.2, 0.1]}),
        config_hash="c" * 64,
        dataset_sha256="d" * 64,
        split_sha256="s" * 64,
    )


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    bundle = ProductionBundle(
        candidate=_candidate(),
        model_name="ciprofloxacin-resistance",
        version=3,
        alias="production",
        run_id="run-abc",
    )
    monkeypatch.setattr(
        app_module, "load_production_bundle", lambda config, alias="production": bundle
    )
    return TestClient(create_app(_config(tmp_path)))


def test_health_reports_the_served_version(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_version": 3,
        "model_alias": "production",
    }


def test_models_current_describes_the_bundle(client: TestClient) -> None:
    body = client.get("/models/current").json()
    assert body["version"] == 3
    assert body["family"] == "lasso"
    assert body["n_features"] == 3
    assert body["run_id"] == "run-abc"


def test_predict_returns_probability_label_and_model(client: TestClient) -> None:
    response = client.post("/predict", json={"features": ["f0", "f1"]})
    assert response.status_code == 200, response.text
    body = response.json()
    assert 0.0 <= body["probability"] <= 1.0
    assert body["label"] in (0, 1)
    assert body["resistant"] is bool(body["label"])
    assert body["label"] == int(body["probability"] >= body["threshold"])
    assert body["n_features_present"] == 2
    assert body["model"]["version"] == 3


def test_predict_accepts_an_isolate_with_no_tracked_mutations(
    client: TestClient,
) -> None:
    response = client.post("/predict", json={"features": []})
    assert response.status_code == 200
    assert response.json()["n_features_present"] == 0


def test_predict_rejects_unknown_feature_with_422(client: TestClient) -> None:
    response = client.post("/predict", json={"features": ["f0", "not_a_feature"]})
    assert response.status_code == 422
    assert "not_a_feature" in response.text


def test_predict_rejects_duplicate_feature_with_422(client: TestClient) -> None:
    response = client.post("/predict", json={"features": ["f0", "f0"]})
    assert response.status_code == 422
    assert "Duplicate" in response.text


def test_predict_rejects_another_antibiotic_with_422(client: TestClient) -> None:
    response = client.post(
        "/predict", json={"features": ["f0"], "antibiotic": "meropenem"}
    )
    assert response.status_code == 422
    assert "ciprofloxacin" in response.text


def test_predict_accepts_the_served_antibiotic(client: TestClient) -> None:
    response = client.post(
        "/predict", json={"features": ["f0"], "antibiotic": "Ciprofloxacin"}
    )
    assert response.status_code == 200


def test_predict_rejects_unexpected_field_with_422(client: TestClient) -> None:
    response = client.post("/predict", json={"features": ["f0"], "dose": 500})
    assert response.status_code == 422


def test_predict_appends_to_the_jsonl_log(
    client: TestClient, tmp_path: Path
) -> None:
    client.post("/predict", json={"features": ["f0", "f1"]})
    client.post("/predict", json={"features": []})
    records = read_predictions(tmp_path / "logs" / "predictions.jsonl")
    assert len(records) == 2
    assert records[0]["model_version"] == 3
    assert records[0]["monitored_features"] == ["f0", "f1"]
    assert records[0]["n_features_present"] == 2
    assert records[0]["latency_ms"] >= 0.0


def test_refused_prediction_is_not_logged(client: TestClient, tmp_path: Path) -> None:
    client.post("/predict", json={"features": ["nope"]})
    assert read_predictions(tmp_path / "logs" / "predictions.jsonl") == []


def test_response_carries_a_request_id_header(client: TestClient) -> None:
    response = client.get("/health")
    assert response.headers["x-request-id"]


def test_explain_without_readable_splits_returns_503(client: TestClient) -> None:
    response = client.post("/explain", json={"features": ["f0"], "top_k": 2})
    assert response.status_code == 503
    assert "background" in response.text


def test_api_refuses_to_start_without_a_production_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(config: AppConfig, alias: str = "production") -> ProductionBundle:
        raise BundleError("No version carries the alias 'production'")

    monkeypatch.setattr(app_module, "load_production_bundle", refuse)
    with pytest.raises(BundleError):
        create_app(_config(tmp_path))


def test_explain_returns_sorted_contributions(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    background = pd.DataFrame(
        {"f0": [0, 1, 0, 1], "f1": [0, 0, 1, 1], "f2": [1, 0, 1, 0]}
    )

    class _Splits:
        val = type("Part", (), {"X": background})()

    monkeypatch.setattr(app_module, "load_splits", lambda config: _Splits())
    response = client.post("/explain", json={"features": ["f0", "f1"], "top_k": 2})
    assert response.status_code == 200, response.text
    body = response.json()
    contributions = body["contributions"]
    assert len(contributions) == 2
    magnitudes = [abs(item["shap_value"]) for item in contributions]
    assert magnitudes == sorted(magnitudes, reverse=True)
    assert {item["feature"] for item in contributions} <= set(SCHEMA)
    present = {item["feature"]: item["value"] for item in contributions}
    for name, value in present.items():
        assert value == int(name in {"f0", "f1"})


def _write_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path)


def test_api_refuses_to_start_when_local_data_is_not_what_was_trained_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from amr.serving import bundle as bundle_module

    config = _config(tmp_path)
    _write_parquet(Path(config.paths.processed), pd.DataFrame({"f0": [0, 1]}))
    bundle = ProductionBundle(
        candidate=_candidate(),  # carries dataset_sha256 = "d" * 64
        model_name="ciprofloxacin-resistance",
        version=3,
        alias="production",
        run_id="run-abc",
    )
    monkeypatch.setattr(
        app_module, "load_production_bundle", lambda cfg, alias="production": bundle
    )
    assert bundle_module.verify_bundle_data(config, bundle), "expected a mismatch"
    with pytest.raises(DataMismatchError, match="not trained on"):
        create_app(config)


def test_absent_data_is_not_a_mismatch(tmp_path: Path) -> None:
    from amr.serving import bundle as bundle_module

    config = _config(tmp_path)  # points at paths that do not exist
    bundle = ProductionBundle(
        candidate=_candidate(),
        model_name="ciprofloxacin-resistance",
        version=3,
        alias="production",
        run_id="run-abc",
    )
    assert bundle_module.verify_bundle_data(config, bundle) == []


def test_matching_data_is_not_a_mismatch(tmp_path: Path) -> None:
    from amr.data.hashing import sha256_file
    from amr.serving import bundle as bundle_module

    config = _config(tmp_path)
    processed = Path(config.paths.processed)
    _write_parquet(processed, pd.DataFrame({"f0": [0, 1]}))
    candidate = _candidate()
    candidate.dataset_sha256 = sha256_file(processed)
    bundle = ProductionBundle(
        candidate=candidate,
        model_name="ciprofloxacin-resistance",
        version=3,
        alias="production",
        run_id="run-abc",
    )
    assert bundle_module.verify_bundle_data(config, bundle) == []
