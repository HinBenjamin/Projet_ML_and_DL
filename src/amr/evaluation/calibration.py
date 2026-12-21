from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, cast

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

Method = Literal["sigmoid", "isotonic"]
VALID_METHODS = ("sigmoid", "isotonic")


def _check_binary_labels(y_true: Sequence[int] | np.ndarray) -> np.ndarray:
    y = np.asarray(y_true).astype(int)
    if len(np.unique(y)) < 2:
        raise ValueError("y_true must contain both classes")
    return y


class ProbabilityCalibrator:
    def __init__(self, method: Method) -> None:
        if method not in VALID_METHODS:
            raise ValueError(f"Unknown calibration method: {method!r}")
        self.method: Method = method
        self.estimator: Any = None

    def fit(self, proba: np.ndarray, y_true: Sequence[int] | np.ndarray) -> ProbabilityCalibrator:
        p = np.asarray(proba, dtype=float)
        y = _check_binary_labels(y_true)
        if len(p) != len(y):
            raise ValueError("proba and y_true must have the same length")
        if self.method == "sigmoid":
            clipped = np.clip(p, 1e-6, 1 - 1e-6)
            logit = np.log(clipped / (1 - clipped))
            self.estimator = LogisticRegression().fit(logit.reshape(-1, 1), y)
        else:
            self.estimator = IsotonicRegression(out_of_bounds="clip").fit(p, y)
        return self

    def transform(self, proba: np.ndarray) -> np.ndarray:
        if self.estimator is None:
            raise RuntimeError("Calibrator must be fitted before transform")
        p = np.asarray(proba, dtype=float)
        if self.method == "sigmoid":
            clipped = np.clip(p, 1e-6, 1 - 1e-6)
            logit = np.log(clipped / (1 - clipped))
            out = self.estimator.predict_proba(logit.reshape(-1, 1))[:, 1]
        else:
            out = self.estimator.predict(p)
        return np.clip(np.asarray(out, dtype=float), 0.0, 1.0)


def select_calibrator(
    y_true: Sequence[int] | np.ndarray,
    proba: Sequence[float] | np.ndarray,
    methods: Sequence[str] = ("sigmoid", "isotonic"),
) -> tuple[ProbabilityCalibrator, dict[str, float]]:
    y = _check_binary_labels(y_true)
    p = np.asarray(proba, dtype=float)
    if len(p) != len(y):
        raise ValueError("proba and y_true must have the same length")
    if len(methods) == 0:
        raise ValueError("At least one calibration method is required")

    calibrators: dict[str, ProbabilityCalibrator] = {}
    briers: dict[str, float] = {}
    for method in methods:
        if method not in VALID_METHODS:
            raise ValueError(f"Unknown calibration method: {method!r}")
        calibrator = ProbabilityCalibrator(cast(Method, method)).fit(p, y)
        calibrated = calibrator.transform(p)
        calibrators[method] = calibrator
        briers[method] = float(brier_score_loss(y, calibrated))

    best_method = min(briers, key=lambda key: briers[key])
    return calibrators[best_method], briers


def reliability_curve_data(
    y_true: Sequence[int] | np.ndarray,
    proba: Sequence[float] | np.ndarray,
    n_bins: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    prob_true, prob_pred = calibration_curve(
        y_true, proba, n_bins=n_bins, strategy="quantile"
    )
    return np.asarray(prob_pred, dtype=float), np.asarray(prob_true, dtype=float)
