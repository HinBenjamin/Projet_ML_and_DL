from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

# baseline_tree is a yardstick, not a candidate: select_winner never picks it.
FAMILIES = (
    "lasso",
    "pca_lr",
    "pls_lr",
    "random_forest",
    "xgboost",
    "baseline_tree",
)
BASELINE_FAMILY = "baseline_tree"
STOCHASTIC_FAMILIES = frozenset({"random_forest", "xgboost"})

_DEFAULTS: dict[str, dict[str, Any]] = {
    "lasso": {"C": 0.05, "max_iter": 5000},
    "pca_lr": {"n_components": 50, "C": 1.0, "max_iter": 5000},
    "pls_lr": {"n_components": 10, "C": 1.0, "max_iter": 5000},
    "random_forest": {},
    "xgboost": {},
    "baseline_tree": {"max_depth": 2},
}


class PLSTransformer(PLSRegression):
    """PLSRegression whose fit_transform returns only X scores (Pipeline-safe)."""

    def fit_transform(self, X: Any, y: Any = None, **fit_params: Any) -> np.ndarray:
        self.fit(X, y, **fit_params)
        return np.asarray(self.transform(X))


def make_model(family: str, params: Mapping[str, Any] | None = None, seed: int = 42) -> Any:
    if family not in FAMILIES:
        raise ValueError(f"Unknown model family: {family!r}. Expected one of {FAMILIES}")
    merged: dict[str, Any] = {**_DEFAULTS[family], **(params or {})}

    if family == "lasso":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        l1_ratio=1.0,
                        solver="liblinear",
                        C=float(merged["C"]),
                        max_iter=int(merged["max_iter"]),
                    ),
                ),
            ]
        )
    if family == "pca_lr":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "pca",
                    PCA(
                        n_components=int(merged["n_components"]),
                        random_state=0,
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        C=float(merged["C"]),
                        max_iter=int(merged["max_iter"]),
                    ),
                ),
            ]
        )
    if family == "pls_lr":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "pls",
                    PLSTransformer(
                        n_components=int(merged["n_components"]),
                        scale=False,
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        C=float(merged["C"]),
                        max_iter=int(merged["max_iter"]),
                    ),
                ),
            ]
        )
    if family == "baseline_tree":
        return DecisionTreeClassifier(**{"random_state": seed, **merged})
    if family == "random_forest":
        return RandomForestClassifier(**{"random_state": seed, "n_jobs": -1, **merged})
    return XGBClassifier(**{"random_state": seed, "n_jobs": -1, **merged})
