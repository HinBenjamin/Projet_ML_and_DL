from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from amr.explain.shap_explainer import linear_shap_values
from amr.models import FAMILIES, STOCHASTIC_FAMILIES, make_model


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
    params = {"n_components": 3} if family in {"pca_lr", "pls_lr"} else {}
    return make_model(family, params, seed=seed).fit(X, y)


def test_families_constant() -> None:
    assert set(FAMILIES) == {
        "lasso",
        "pca_lr",
        "pls_lr",
        "random_forest",
        "xgboost",
        "baseline_tree",
    }
    assert STOCHASTIC_FAMILIES == {"random_forest", "xgboost"}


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


def test_unfitted_model_refuses_to_predict() -> None:
    X, _ = _data()
    with pytest.raises(NotFittedError):
        make_model("lasso", {}, seed=42).predict_proba(X)


def test_baseline_tree_is_a_family_but_never_a_candidate() -> None:
    from sklearn.tree import DecisionTreeClassifier

    from amr.models import BASELINE_FAMILY, FAMILIES

    assert BASELINE_FAMILY in FAMILIES
    model = make_model(BASELINE_FAMILY, {"max_depth": 2}, seed=42)
    assert isinstance(model, DecisionTreeClassifier)
    assert model.max_depth == 2


def test_param_grid_without_lists_is_a_single_combination() -> None:
    from amr.models import param_grid

    assert param_grid({"C": 0.05, "max_iter": 5000}) == [{"C": 0.05, "max_iter": 5000}]


def test_param_grid_expands_every_combination() -> None:
    from amr.models import param_grid

    grid = param_grid({"C": [0.1, 1.0], "max_depth": [2, 3], "max_iter": 500})
    assert len(grid) == 4
    assert all(combo["max_iter"] == 500 for combo in grid)
    assert {(c["C"], c["max_depth"]) for c in grid} == {
        (0.1, 2),
        (0.1, 3),
        (1.0, 2),
        (1.0, 3),
    }


def test_param_grid_of_an_empty_config_still_yields_one_fit() -> None:
    from amr.models import param_grid

    assert param_grid({}) == [{}]
