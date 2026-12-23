from __future__ import annotations

import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

import amr.benchmark.candidate as candidate_module
from amr.benchmark import (
    BenchmarkResult,
    baseline_gap,
    load_candidate,
    save_candidate,
    select_winner,
    train_candidate,
)
from amr.config import AppConfig, load_config
from amr.data.loader import SplitData, Splits
from amr.explain.shap_explainer import UnsupportedExplainerError

CONFIG_PATH = Path("configs/ciprofloxacin.yaml")


def _config() -> AppConfig:
    data = load_config(CONFIG_PATH).model_dump()
    data["benchmark"].update(
        {
            "n_splits": 3,
            "inner_val_fraction": 0.25,
            "seeds": [1, 2],
            "final_seed": 42,
        }
    )
    data["models"]["random_forest"] = {"n_estimators": 10}
    return AppConfig.model_validate(data)


def _part(
    n: int,
    p: int,
    prefix: str,
    seed: int,
    index_offset: int,
    n_groups: int,
) -> SplitData:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        rng.integers(0, 2, size=(n, p)),
        columns=[f"f{j}" for j in range(p)],
        index=range(index_offset, index_offset + n),
    )
    y = pd.Series(
        ((X["f0"].to_numpy() + rng.integers(0, 2, size=n)) > 0).astype(int),
        name="y",
    )
    groups = pd.Series([f"{prefix}{i % n_groups}" for i in range(n)], name="mlst_group")
    return SplitData(X=X, y=y, groups=groups)


def _splits() -> Splits:
    return Splits(
        train=_part(150, 5, "train_g", 0, index_offset=1000, n_groups=10),
        val=_part(60, 5, "val_g", 1, index_offset=2000, n_groups=2),
        # Enough rows per group to clear subgroup_metrics' min_per_class floor.
        test=_part(160, 5, "test_g", 2, index_offset=3000, n_groups=2),
    )


def test_select_winner_uses_mean_pr_auc() -> None:
    result = BenchmarkResult(
        folds=pd.DataFrame(),
        summary=pd.DataFrame(
            {
                "family": ["lasso", "lasso", "pca_lr", "pca_lr"],
                "pr_auc_mean": [0.80, 0.80, 0.90, 0.91],
            }
        ),
        winner="pca_lr",
        calibration_method="sigmoid",
    )
    assert select_winner(result) == "pca_lr"


def test_train_candidate_lasso_artifact_and_metrics() -> None:
    config = _config()
    splits = _splits()
    candidate = train_candidate(config, splits, family="lasso", calibration_method="sigmoid")
    assert candidate.feature_schema == list(splits.train.X.columns)
    assert 0.0 <= candidate.threshold <= 1.0
    for metrics in (candidate.val_metrics, candidate.test_metrics):
        assert set(metrics) >= {"pr_auc", "roc_auc", "f1", "recall", "brier"}
        assert all(np.isfinite(v) for v in metrics.values())
    assert set(candidate.test_ci) == {"pr_auc", "roc_auc", "brier", "f1", "recall"}
    for lo, hi in candidate.test_ci.values():
        assert lo <= hi
    assert not candidate.subgroups.empty
    assert (candidate.subgroups["n"] >= 30).all()
    assert not candidate.shap_global.empty
    assert list(candidate.shap_global.columns) == ["feature", "mean_abs_shap"]
    assert len(candidate.config_hash) == 64
    assert len(candidate.split_sha256) == 64
    assert isinstance(candidate.dataset_sha256, str)

    probs = candidate.predict_proba(splits.val.X)
    assert probs.shape == (len(splits.val.X),)
    assert ((probs >= 0) & (probs <= 1)).all()
    labels = candidate.predict(splits.val.X)
    assert set(np.unique(labels)) <= {0, 1}


def test_train_candidate_never_sees_val_or_test(monkeypatch: pytest.MonkeyPatch) -> None:
    real_make_model = candidate_module.make_model
    seen: list[set[int]] = []

    class SpyModel:
        def __init__(self, inner: Any) -> None:
            self.inner = inner

        def fit(self, X: pd.DataFrame, y: Any, **kwargs: Any) -> SpyModel:
            seen.append(set(int(i) for i in X.index))
            eval_set = kwargs.get("eval_set")
            if eval_set is not None:
                seen.append(set(int(i) for i in eval_set[0].index))
            self.inner.fit(X, y, **kwargs)
            return self

        def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
            return self.inner.predict_proba(X)

    def spy_make_model(family: str, params: Any = None, seed: int = 42) -> Any:
        return SpyModel(real_make_model(family, params, seed))

    monkeypatch.setattr(candidate_module, "make_model", spy_make_model)
    splits = _splits()
    train_candidate(_config(), splits, family="lasso", calibration_method="sigmoid")
    assert seen
    train_indices = set(int(i) for i in splits.train.X.index)
    val_indices = set(int(i) for i in splits.val.X.index)
    test_indices = set(int(i) for i in splits.test.X.index)
    for indices in seen:
        assert indices <= train_indices
        assert indices.isdisjoint(val_indices)
        assert indices.isdisjoint(test_indices)


def test_save_and_load_candidate_roundtrip(tmp_path: Path) -> None:
    splits = _splits()
    candidate = train_candidate(_config(), splits, family="lasso", calibration_method="isotonic")
    path = save_candidate(candidate, tmp_path / "candidate.joblib")
    loaded = load_candidate(path)
    assert loaded.calibration_method == "isotonic"
    assert loaded.feature_schema == candidate.feature_schema
    before = candidate.predict_proba(splits.val.X)
    after = loaded.predict_proba(splits.val.X)
    assert np.allclose(before, after)
    assert np.array_equal(candidate.predict(splits.val.X), loaded.predict(splits.val.X))


def test_candidate_survives_a_model_without_an_explainer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Every configured family is explainable since the MLP was dropped, so the
    # fallback is reached only by a model explain_global cannot handle.
    def unsupported(*args: object, **kwargs: object) -> object:
        raise UnsupportedExplainerError("no explainer")

    monkeypatch.setattr(candidate_module, "explain_global", unsupported)
    splits = _splits()
    candidate = train_candidate(_config(), splits, family="lasso", calibration_method="sigmoid")
    assert candidate.shap_global.empty
    assert list(candidate.shap_global.columns) == ["feature", "mean_abs_shap"]
    assert candidate.predict_proba(splits.test.X).shape == (len(splits.test.X),)


def test_predict_proba_rejects_reordered_columns() -> None:
    splits = _splits()
    candidate = train_candidate(_config(), splits, family="lasso", calibration_method="sigmoid")
    with pytest.raises(ValueError, match="feature_schema"):
        candidate.predict_proba(splits.val.X[list(reversed(splits.val.X.columns))])


def _summary(**pr_auc_by_family: float) -> pd.DataFrame:
    # f1_mean tracks pr_auc_mean here; the gap tests only need both present.
    return pd.DataFrame(
        [
            {"family": family, "pr_auc_mean": value, "f1_mean": value - 0.01}
            for family, value in pr_auc_by_family.items()
        ]
    )


def _result(summary: pd.DataFrame) -> Any:
    return SimpleNamespace(summary=summary)


def test_select_winner_never_returns_the_baseline() -> None:
    # The tree wins on score and must still not be promoted.
    winner = select_winner(_result(_summary(lasso=0.70, baseline_tree=0.95)))
    assert winner == "lasso"


def test_select_winner_warns_when_the_baseline_wins() -> None:
    with pytest.warns(UserWarning, match="earns nothing"):
        select_winner(_result(_summary(lasso=0.70, baseline_tree=0.95)))


def test_select_winner_is_quiet_when_the_model_earns_its_place() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert select_winner(_result(_summary(lasso=0.95, baseline_tree=0.40))) == "lasso"


def test_select_winner_still_works_without_a_baseline() -> None:
    assert select_winner(_result(_summary(lasso=0.80, xgboost=0.90))) == "xgboost"


def test_select_winner_refuses_a_baseline_only_summary() -> None:
    with pytest.raises(ValueError, match="only the baseline"):
        select_winner(_result(_summary(baseline_tree=0.95)))


def test_baseline_gap_reports_winner_and_baseline_on_both_metrics() -> None:
    gap = baseline_gap(_result(_summary(lasso=0.80, xgboost=0.90, baseline_tree=0.40)))
    assert gap is not None
    assert gap["winner"] == "xgboost"
    assert gap["pr_auc_mean"] == (0.90, 0.40)
    # F1 is reported too: PR-AUC flatters a continuous model against a tree.
    assert gap["f1_mean"] == pytest.approx((0.89, 0.39))


def test_baseline_gap_is_none_without_a_baseline() -> None:
    assert baseline_gap(_result(_summary(lasso=0.80))) is None


def test_baseline_gap_survives_a_summary_without_the_metrics() -> None:
    thin = pd.DataFrame([{"family": "lasso", "pr_auc_mean": 0.9}])
    assert baseline_gap(_result(thin)) is None
