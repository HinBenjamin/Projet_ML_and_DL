import numpy as np
import pandas as pd
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from amr.explain.shap_explainer import (
    UnsupportedExplainerError,
    explain_global,
    explain_local,
    linear_shap_values,
)


@pytest.fixture()
def tiny_data():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.integers(0, 2, size=(300, 6)), columns=[f"f{i}" for i in range(6)])
    y = pd.Series((X["f0"] * 0.8 + X["f1"] * 0.4 + rng.normal(0, 0.1, 300)) > 0.6).astype(int)
    return X.iloc[:200], y.iloc[:200], X.iloc[200:], y.iloc[200:]


def test_explain_global_sorted_and_limited(tiny_data):
    X_train, y_train, X_val, _ = tiny_data
    model = XGBClassifier(n_estimators=10, max_depth=2, random_state=0).fit(X_train, y_train)
    df = explain_global(model, X_val, max_samples=50)
    assert list(df.columns) == ["feature", "mean_abs_shap"]
    assert len(df) == 6
    assert df["mean_abs_shap"].is_monotonic_decreasing


def test_explain_local_top_k(tiny_data):
    X_train, y_train, X_val, _ = tiny_data
    model = XGBClassifier(n_estimators=10, max_depth=2, random_state=0).fit(X_train, y_train)
    out = explain_local(model, X_val.iloc[[0]], background=X_val.iloc[:50], top_k=3)
    assert list(out.columns) == ["feature", "value", "shap"]
    assert len(out) == 3
    assert out["shap"].abs().is_monotonic_decreasing


def test_linear_pipeline_additivity(tiny_data):
    X_train, y_train, X_val, _ = tiny_data
    pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(penalty="l1", solver="liblinear", C=0.5, max_iter=1000),
    ).fit(np.asarray(X_train, dtype=float), y_train)
    X_eval = X_val.iloc[:20].astype(float)
    values, base = linear_shap_values(pipe, X_eval)
    margin = pipe.decision_function(np.asarray(X_eval, dtype=float))
    assert np.allclose(values.sum(axis=1) + base, margin, atol=1e-6)


class _PLS(PLSRegression):
    def fit_transform(self, X, y=None, **fit_params):
        return self.fit(X, y, **fit_params).transform(X)


@pytest.mark.parametrize("reducer", [PCA(n_components=3), _PLS(n_components=3)])
def test_linear_pipeline_additivity_with_reducer(tiny_data, reducer):
    X_train, y_train, X_val, _ = tiny_data
    pipe = make_pipeline(
        StandardScaler(),
        reducer,
        LogisticRegression(max_iter=1000),
    ).fit(np.asarray(X_train, dtype=float), y_train)
    X_eval = X_val.iloc[:20].astype(float)
    values, base = linear_shap_values(pipe, X_eval)
    margin = pipe.decision_function(np.asarray(X_eval, dtype=float))
    assert np.allclose(values.sum(axis=1) + base, margin, atol=1e-6)


def test_tree_local_uses_background(tiny_data):
    X_train, y_train, X_val, _ = tiny_data
    model = XGBClassifier(n_estimators=10, max_depth=2, random_state=0).fit(X_train, y_train)
    row = X_val.iloc[[0]]
    out1 = explain_local(model, row, background=X_val.iloc[:50], top_k=6)
    out2 = explain_local(model, row, background=1 - X_val.iloc[:50], top_k=6)
    s1 = out1.set_index("feature")["shap"]
    s2 = out2.set_index("feature")["shap"]
    assert not np.allclose(s1.loc[s2.index].to_numpy(), s2.to_numpy())


def test_linear_shap_rejects_reordered_columns(tiny_data):
    X_train, y_train, X_val, _ = tiny_data
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(
        X_train, y_train
    )
    with pytest.raises(ValueError, match="columns"):
        linear_shap_values(pipe, X_val[X_val.columns[::-1]].head(5))


def test_unsupported_model_raises(tiny_data):
    _, _, X_val, _ = tiny_data
    with pytest.raises(UnsupportedExplainerError):
        explain_global(object(), X_val)


def test_mlp_model_raises(tiny_data):
    X_train, y_train, X_val, _ = tiny_data
    model = MLPClassifier(hidden_layer_sizes=(8,), max_iter=500, random_state=0)
    model.fit(X_train, y_train)
    with pytest.raises(UnsupportedExplainerError):
        explain_global(model, X_val)
