from __future__ import annotations

import pandas as pd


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
