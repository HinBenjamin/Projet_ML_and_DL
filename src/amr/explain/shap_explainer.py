from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

UNSUPPORTED_MESSAGE = "Model family has no supported SHAP explainer"
# shortcut: MLP serving models are rejected until a KernelExplainer is added (spec 6.5)


class UnsupportedExplainerError(Exception):
    pass


def _check_model_columns(model: Any, X: pd.DataFrame, arg_name: str) -> None:
    expected = getattr(model, "feature_names_in_", None)
    if expected is not None and list(X.columns) != list(expected):
        raise ValueError(
            f"{arg_name} columns must match the model's training feature names and order"
        )


def _align_background(
    model: Any, background: pd.DataFrame, columns: pd.Index
) -> pd.DataFrame:
    expected = getattr(model, "feature_names_in_", None)
    if expected is not None:
        _check_model_columns(model, background, "background")
        return background
    if set(background.columns) != set(columns):
        raise ValueError("background columns must match x_row columns")
    return background[list(columns)]


def _linear_margin_weights(model: Any) -> tuple[np.ndarray, float]:
    """Return coefficients and intercept of the margin in original feature space."""
    if isinstance(model, LogisticRegression):
        if model.coef_.shape[0] != 1:
            raise UnsupportedExplainerError(UNSUPPORTED_MESSAGE)
        return model.coef_.ravel().astype(float).copy(), float(model.intercept_[0])

    if not isinstance(model, Pipeline):
        raise UnsupportedExplainerError(UNSUPPORTED_MESSAGE)

    steps = [step for _, step in model.steps if step is not None and step != "passthrough"]
    if not steps or not isinstance(steps[-1], LogisticRegression):
        raise UnsupportedExplainerError(UNSUPPORTED_MESSAGE)
    final = steps[-1]
    if final.coef_.shape[0] != 1:
        raise UnsupportedExplainerError(UNSUPPORTED_MESSAGE)
    coef = final.coef_.ravel().astype(float).copy()
    intercept = float(final.intercept_[0])

    for step in reversed(steps[:-1]):
        if isinstance(step, StandardScaler):
            scale = np.asarray(step.scale_, dtype=float)
            mean = np.asarray(step.mean_, dtype=float)
            coef = coef / scale
            intercept -= float(coef @ mean)
        elif isinstance(step, PCA):
            coef = coef @ np.asarray(step.components_, dtype=float)
            intercept -= float(coef @ np.asarray(step.mean_, dtype=float))
        elif isinstance(step, PLSRegression):
            rotations = np.asarray(step.x_rotations_, dtype=float)
            mean = np.asarray(step._x_mean, dtype=float)
            std = np.asarray(step._x_std, dtype=float)
            coef = (coef @ rotations.T) / std
            intercept -= float(coef @ mean)
        else:
            raise UnsupportedExplainerError(UNSUPPORTED_MESSAGE)
    return coef, intercept


def _tree_shap_matrix(
    model: Any, X: pd.DataFrame, background: pd.DataFrame | None = None
) -> np.ndarray:
    if background is None:
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(X)
    else:
        explainer = shap.TreeExplainer(
            model, data=background.to_numpy(dtype=float)
        )
        values = explainer.shap_values(X.to_numpy(dtype=float))
    if isinstance(values, list):
        return np.asarray(values[-1], dtype=float)
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 3:
        return arr[:, :, -1]
    if arr.ndim != 2:
        raise UnsupportedExplainerError(UNSUPPORTED_MESSAGE)
    return arr


def _is_tree_model(model: Any) -> bool:
    return isinstance(model, (XGBClassifier, RandomForestClassifier))


def _is_linear_model(model: Any) -> bool:
    if isinstance(model, LogisticRegression):
        return True
    if isinstance(model, Pipeline):
        try:
            _linear_margin_weights(model)
        except UnsupportedExplainerError:
            return False
        return True
    return False


def linear_shap_values(model: Any, X: pd.DataFrame) -> tuple[np.ndarray, float]:
    _check_model_columns(model, X, "X")
    coef, intercept = _linear_margin_weights(model)
    X_np = X.to_numpy(dtype=float)
    if X_np.shape[1] != len(coef):
        raise ValueError(
            f"Model expects {len(coef)} features, got {X_np.shape[1]}"
        )
    background = X_np.mean(axis=0)
    values = (X_np - background) * coef
    base = intercept + float(coef @ background)
    return values, base


def explain_global(
    model: Any,
    X_val: pd.DataFrame,
    max_samples: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    if max_samples < 1:
        raise ValueError("max_samples must be >= 1")
    if len(X_val) == 0:
        raise ValueError("X_val must not be empty")
    if len(X_val) > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X_val), size=max_samples, replace=False)
        X = X_val.iloc[idx]
    else:
        X = X_val
    _check_model_columns(model, X, "X_val")

    if _is_tree_model(model):
        values = _tree_shap_matrix(model, X)
    elif _is_linear_model(model):
        values, _ = linear_shap_values(model, X)
    else:
        raise UnsupportedExplainerError(UNSUPPORTED_MESSAGE)

    mean_abs = np.abs(values).mean(axis=0)
    out = pd.DataFrame({"feature": list(X.columns), "mean_abs_shap": mean_abs})
    return out.sort_values("mean_abs_shap", ascending=False, kind="mergesort").reset_index(
        drop=True
    )


def explain_local(
    model: Any,
    x_row: pd.DataFrame,
    background: pd.DataFrame,
    top_k: int = 10,
) -> pd.DataFrame:
    if len(x_row) != 1:
        raise ValueError("x_row must contain exactly one row")
    if len(background) == 0:
        raise ValueError("background must not be empty")
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    _check_model_columns(model, x_row, "x_row")
    background = _align_background(model, background, x_row.columns)

    if _is_tree_model(model):
        values = _tree_shap_matrix(model, x_row, background)[0]
    elif _is_linear_model(model):
        coef, _ = _linear_margin_weights(model)
        x_np = x_row.to_numpy(dtype=float)[0]
        bg_np = background.to_numpy(dtype=float)
        if x_np.shape[0] != len(coef):
            raise ValueError(f"Model expects {len(coef)} features, got {x_np.shape[0]}")
        values = coef * (x_np - bg_np.mean(axis=0))
    else:
        raise UnsupportedExplainerError(UNSUPPORTED_MESSAGE)

    out = pd.DataFrame(
        {
            "feature": list(x_row.columns),
            "value": x_row.iloc[0].to_numpy(),
            "shap": np.asarray(values, dtype=float),
        }
    )
    out = out.assign(_abs=out["shap"].abs())
    out = out.sort_values("_abs", ascending=False, kind="mergesort").head(top_k)
    return out[["feature", "value", "shap"]].reset_index(drop=True)
