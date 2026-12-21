from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def as_binary_labels(
    y: Sequence[object] | np.ndarray, name: str = "y_true"
) -> np.ndarray:
    """Return validated 0/1 labels as ints; rejects NaN and fractional values."""
    arr = np.asarray(y)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D array")
    try:
        values = arr.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain only binary values (0 or 1)") from exc
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains non-finite values")
    if not np.isin(values, (0.0, 1.0)).all():
        raise ValueError(f"{name} must contain only binary values (0 or 1)")
    out = values.astype(int)
    if len(np.unique(out)) < 2:
        raise ValueError(f"{name} must contain both classes")
    return out


def as_probabilities(
    proba: Sequence[object] | np.ndarray, name: str = "proba"
) -> np.ndarray:
    """Return validated probabilities as float array in [0, 1]."""
    arr = np.asarray(proba)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D array")
    try:
        values = arr.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain numeric probabilities") from exc
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains non-finite values")
    if ((values < 0.0) | (values > 1.0)).any():
        raise ValueError(f"{name} must be in [0, 1]")
    return values


def _ensure_binary(values: pd.DataFrame | pd.Series, name: str) -> None:
    if values.isna().to_numpy().any():
        raise ValueError(f"{name} contains missing values")
    invalid = ((values != 0) & (values != 1)).to_numpy().any()
    if invalid:
        raise ValueError(f"{name} must contain only binary values (0 or 1)")


def validate_features(X: pd.DataFrame) -> pd.DataFrame:
    if X.empty or X.shape[1] == 0:
        raise ValueError("features frame must not be empty")
    if not X.columns.is_unique:
        raise ValueError("feature names must be unique")
    _ensure_binary(X, "features")
    return X


def validate_labels(y: pd.Series) -> pd.Series:
    if len(y) == 0:
        raise ValueError("labels must not be empty")
    _ensure_binary(y, "labels")
    return y


def validate_metadata(meta: pd.DataFrame) -> pd.DataFrame:
    if len(meta) == 0:
        raise ValueError("metadata must not be empty")
    missing = {"mlst_group", "split", "y"} - set(meta.columns)
    if missing:
        raise ValueError(f"metadata missing columns: {sorted(missing)}")
    return meta
