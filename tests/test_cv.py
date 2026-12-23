from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from amr.benchmark import METRIC_NAMES, run_benchmark
from amr.benchmark.cv import outer_grouped_splits
from amr.config import AppConfig, load_config
from amr.data.loader import SplitData, Splits, effective_groups

CONFIG_PATH = Path("configs/ciprofloxacin.yaml")


class _ExplodingSplit:
    def __getattr__(self, name: str) -> object:
        raise AssertionError(f"run_benchmark accessed forbidden split attribute {name!r}")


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


def _part(n: int, p: int, prefix: str, seed: int) -> SplitData:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        rng.integers(0, 2, size=(n, p)),
        columns=[f"f{j}" for j in range(p)],
    )
    y = pd.Series(((X["f0"] + rng.integers(0, 2, size=n)) > 0).astype(int), name="y")
    groups = pd.Series([f"{prefix}{i % 10}" for i in range(n)], name="mlst_group")
    return SplitData(X=X, y=y, groups=groups)


def _splits() -> Splits:
    return Splits(
        train=_part(150, 5, "train_g", seed=0),
        val=_ExplodingSplit(),  # type: ignore[arg-type]
        test=_ExplodingSplit(),  # type: ignore[arg-type]
    )


def test_effective_groups_unknown_uses_sra() -> None:
    meta = pd.DataFrame(
        {
            "mlst_group": ["ST131", "unknown", "unknown"],
            "sra": ["SRR1", "SRR2", "SRR3"],
        }
    )
    groups = effective_groups(meta, "mlst_group")
    assert groups.tolist() == ["ST131", "SRR2", "SRR3"]


def test_outer_splits_do_not_leak_groups() -> None:
    train = _part(150, 5, "train_g", seed=0)
    groups = train.groups.to_numpy()
    y = train.y.to_numpy()
    splits = outer_grouped_splits(y, groups, n_splits=3, seed=42)
    assert len(splits) == 3
    all_test_groups: list[str] = []
    for train_idx, test_idx in splits:
        train_groups = set(groups[train_idx])
        test_groups = set(groups[test_idx])
        assert train_groups.isdisjoint(test_groups)
        all_test_groups.extend(test_groups)
        assert len(test_idx) > 0
    assert set(all_test_groups) == set(groups)
    assert sum(len(test_idx) for _, test_idx in splits) == len(groups)


def test_run_benchmark_nested_cv_without_test_access() -> None:
    config = _config()
    splits = _splits()
    result = run_benchmark(config, splits, families=["lasso", "random_forest"])

    assert result.winner in {"lasso", "random_forest"}
    assert result.calibration_method in {"sigmoid", "isotonic"}
    assert set(result.folds["method"]) == {"sigmoid", "isotonic"}

    lasso_folds = result.folds[result.folds["family"] == "lasso"]
    rf_folds = result.folds[result.folds["family"] == "random_forest"]
    assert len(lasso_folds) == 3 * 2  # 3 folds, 2 methods, 1 seed
    assert len(rf_folds) == 3 * 2 * 2  # 3 folds, 2 methods, 2 seeds

    assert set(result.summary.loc[result.summary["family"] == "lasso", "seed"]) == {
        config.benchmark.final_seed
    }
    assert set(result.summary.loc[result.summary["family"] == "random_forest", "seed"]) == {
        1,
        2,
    }
    assert (result.summary["n_folds"] == 3).all()
    for name in METRIC_NAMES:
        assert f"{name}_mean" in result.summary.columns
        assert f"{name}_std" in result.summary.columns
        assert np.isfinite(result.summary[f"{name}_mean"]).all()
    assert result.folds["threshold"].between(0.0, 1.0).all()
    assert result.folds["pr_auc"].between(0.0, 1.0).all()


def test_select_on_inner_keeps_the_better_candidate() -> None:
    from amr.benchmark.cv import select_on_inner

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.integers(0, 2, size=(120, 4)), columns=list("abcd"))
    y = X["a"].to_numpy()  # perfectly predictable from one feature
    # C=1e-6 shrinks the lasso to nothing; C=1.0 can fit. The search must notice.
    model, chosen = select_on_inner(
        "lasso",
        {"C": [1e-6, 1.0], "max_iter": 2000},
        X.iloc[:80],
        y[:80],
        X.iloc[80:],
        y[80:],
        seed=42,
    )
    assert chosen["C"] == 1.0
    assert model is not None


def test_select_on_inner_does_one_fit_when_nothing_is_searched() -> None:
    import amr.benchmark.cv as cv_module
    from amr.benchmark.cv import select_on_inner

    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.integers(0, 2, size=(60, 3)), columns=list("abc"))
    y = X["a"].to_numpy()
    calls = []
    real = cv_module.make_model

    def counting(family, params=None, seed=42):
        calls.append(params)
        return real(family, params, seed=seed)

    cv_module.make_model = counting
    try:
        _, chosen = select_on_inner(
            "lasso", {"C": 0.5, "max_iter": 500}, X.iloc[:40], y[:40], X.iloc[40:], y[40:], 42
        )
    finally:
        cv_module.make_model = real
    assert len(calls) == 1, "a config without lists must not cost extra fits"
    assert chosen == {"C": 0.5, "max_iter": 500}


def test_benchmark_records_the_hyperparameters_it_chose() -> None:
    import json

    config = _config()
    result = run_benchmark(config, _splits(), families=["lasso"])
    assert "params" in result.folds.columns
    chosen = {json.loads(p)["C"] for p in result.folds["params"]}
    assert chosen <= set(config.models.lasso["C"])
