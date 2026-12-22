from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from amr.explain.shap_explainer import linear_shap_values
from amr.models import FAMILIES, STOCHASTIC_FAMILIES, make_model

MLP_FAST = {
    "hidden_dims": [16, 8],
    "dropout": [0.0, 0.0],
    "max_epochs": 5,
    "patience": 3,
    "batch_size": 32,
}


def _data(n: int = 120, p: int = 12, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        rng.integers(0, 2, size=(n, p)),
        columns=[f"f{i}" for i in range(p)],
    )
    signal = X["f0"].to_numpy() + rng.integers(0, 2, size=n)
    y = pd.Series((signal > 0).astype(int), name="y")
    return X, y


def _fit(family: str, X: pd.DataFrame, y: pd.Series, seed: int = 42):
    if family == "mlp":
        params = MLP_FAST
    elif family == "pca_lr":
        params = {"n_components": 3}
    elif family == "pls_lr":
        params = {"n_components": 3}
    else:
        params = {}
    model = make_model(family, params, seed=seed)
    if family == "mlp":
        model.fit(X, y, eval_set=(X.iloc[:40], y.iloc[:40]))
    else:
        model.fit(X, y)
    return model


def test_families_constant() -> None:
    assert set(FAMILIES) == {
        "lasso",
        "pca_lr",
        "pls_lr",
        "random_forest",
        "xgboost",
        "mlp",
    }
    assert STOCHASTIC_FAMILIES == {"random_forest", "xgboost", "mlp"}


@pytest.mark.parametrize("family", FAMILIES)
def test_each_family_fits_and_predicts_probabilities(family: str) -> None:
    X, y = _data()
    model = _fit(family, X, y)
    proba = model.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert np.isfinite(proba).all()
    assert ((proba >= 0.0) & (proba <= 1.0)).all()
    assert np.allclose(proba.sum(axis=1), 1.0)


@pytest.mark.parametrize("family", ["lasso", "pca_lr", "pls_lr"])
def test_deterministic_families_ignore_seed(family: str) -> None:
    X, y = _data()
    a = make_model(family, {"n_components": 3} if "lr" in family else {}, seed=42)
    b = make_model(family, {"n_components": 3} if "lr" in family else {}, seed=7)
    a.fit(X, y)
    b.fit(X, y)
    assert np.allclose(a.predict_proba(X), b.predict_proba(X))


def test_unknown_family_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown model family"):
        make_model("svm")


@pytest.mark.parametrize("family", ["pca_lr", "pls_lr"])
def test_linear_shap_additivity_for_pca_and_pls(family: str) -> None:
    X, y = _data(n=150)
    params = {"n_components": 4, "C": 1.0, "max_iter": 5000}
    model = make_model(family, params, seed=42).fit(X, y)
    values, base = linear_shap_values(model, X)
    margin = values.sum(axis=1) + base
    assert np.allclose(margin, model.decision_function(X), atol=1e-8)


def test_mlp_requires_fit_before_predict() -> None:
    X, _ = _data()
    model = make_model("mlp", MLP_FAST, seed=42)
    with pytest.raises(NotFittedError):
        model.predict_proba(X)


def test_mlp_eval_set_and_best_state_restoration() -> None:
    X, y = _data()
    model = make_model("mlp", MLP_FAST, seed=42)
    model.fit(X, y, eval_set=(X.iloc[40:], y.iloc[40:]))
    assert model.best_val_pr_auc_ >= 0.0
    assert model.predict_proba(X).shape == (len(X), 2)
