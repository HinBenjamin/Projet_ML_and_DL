from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Request

from amr.config import AppConfig, load_config
from amr.data.loader import load_splits
from amr.explain.shap_explainer import UnsupportedExplainerError, explain_local
from amr.monitoring.prediction_log import append_prediction, prediction_record
from amr.serving.bundle import (
    DataMismatchError,
    ProductionBundle,
    load_production_bundle,
    monitored_features,
    verify_bundle_data,
)
from amr.serving.schemas import (
    ExplainRequest,
    ExplainResponse,
    FeatureContribution,
    HealthResponse,
    ModelInfo,
    PredictRequest,
    PredictResponse,
    features_to_frame,
)

logger = logging.getLogger("amr.serving")
BACKGROUND_SAMPLES = 100


def _model_info(bundle: ProductionBundle) -> ModelInfo:
    candidate = bundle.candidate
    return ModelInfo(
        name=bundle.model_name,
        version=bundle.version,
        alias=bundle.alias,
        run_id=bundle.run_id,
        family=candidate.family,
        threshold=candidate.threshold,
        calibration_method=candidate.calibration_method,
        n_features=len(candidate.feature_schema),
    )


def _frame_or_422(
    request: PredictRequest, bundle: ProductionBundle, served_antibiotic: str
) -> pd.DataFrame:
    if (
        request.antibiotic is not None
        and request.antibiotic.strip().lower() != served_antibiotic.lower()
    ):
        raise HTTPException(
            status_code=422,
            detail=f"This model only predicts {served_antibiotic!r}",
        )
    try:
        return features_to_frame(request.features, bundle.feature_schema)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def create_app(config: AppConfig | None = None, *, alias: str = "production") -> FastAPI:
    """Build the API. Loading the production model is a startup requirement."""
    cfg = config or load_config(Path("configs/ciprofloxacin.yaml"))
    bundle = load_production_bundle(cfg, alias=alias)
    mismatches = verify_bundle_data(cfg, bundle)
    if mismatches:
        raise DataMismatchError(
            "Refusing to serve against data the model was not trained on: "
            + "; ".join(mismatches)
        )
    background: dict[str, pd.DataFrame] = {}
    monitored = monitored_features(bundle, cfg.drift.top_n_features)

    app = FastAPI(
        title="AMR Intelligence API",
        version=str(bundle.version),
        summary=f"Resistance prediction for {cfg.serving.antibiotic}",
    )

    @app.middleware("http")
    async def log_requests(request: Request, call_next: Any) -> Any:
        request_id = str(uuid.uuid4())
        started = time.perf_counter()
        response = await call_next(request)
        logger.info(
            "request",
            extra={
                "request_id": request_id,
                "endpoint": request.url.path,
                "status_code": response.status_code,
                "latency_ms": round((time.perf_counter() - started) * 1000, 3),
                "model_version": bundle.version,
            },
        )
        response.headers["x-request-id"] = request_id
        return response

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok", model_version=bundle.version, model_alias=bundle.alias
        )

    @app.get("/models/current", response_model=ModelInfo)
    def current_model() -> ModelInfo:
        return _model_info(bundle)

    @app.post("/predict", response_model=PredictResponse)
    def predict(payload: PredictRequest) -> PredictResponse:
        started = time.perf_counter()
        frame = _frame_or_422(payload, bundle, cfg.serving.antibiotic)
        probability = float(bundle.candidate.predict_proba(frame)[0])
        label = int(probability >= bundle.threshold)
        append_prediction(
            cfg.paths.predictions_log,
            prediction_record(
                request_id=str(uuid.uuid4()),
                n_features_present=len(payload.features),
                monitored_features=sorted(set(payload.features) & set(monitored)),
                probability=probability,
                label=label,
                threshold=bundle.threshold,
                model_name=bundle.model_name,
                model_version=bundle.version,
                model_alias=bundle.alias,
                latency_ms=(time.perf_counter() - started) * 1000,
            ),
        )
        return PredictResponse(
            probability=probability,
            label=label,
            resistant=bool(label),
            threshold=bundle.threshold,
            n_features_present=len(payload.features),
            model=_model_info(bundle),
        )

    @app.post("/explain", response_model=ExplainResponse)
    def explain(payload: ExplainRequest) -> ExplainResponse:
        frame = _frame_or_422(payload, bundle, cfg.serving.antibiotic)
        if "val" not in background:
            try:
                background["val"] = load_splits(cfg).val.X.head(BACKGROUND_SAMPLES)
            except (FileNotFoundError, ValueError) as exc:
                raise HTTPException(
                    status_code=503,
                    detail=(
                        "SHAP needs the validation split as background and it is "
                        f"not readable at {cfg.paths.splits_dir!r}: {exc}"
                    ),
                ) from exc
        try:
            top = explain_local(
                bundle.candidate.model,
                frame,
                background["val"],
                top_k=payload.top_k,
            )
        except UnsupportedExplainerError as exc:
            raise HTTPException(
                status_code=501,
                detail=f"Model family {bundle.candidate.family!r} has no explainer: {exc}",
            ) from exc

        probability = float(bundle.candidate.predict_proba(frame)[0])
        return ExplainResponse(
            probability=probability,
            label=int(probability >= bundle.threshold),
            contributions=[
                FeatureContribution(
                    feature=str(row.feature),
                    value=int(row.value),
                    shap_value=float(row.shap),
                )
                for row in top.itertuples(index=False)
            ],
            model=_model_info(bundle),
        )

    return app
