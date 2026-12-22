import numpy as np
import pandas as pd
import pytest

from amr.evaluation.subgroups import subgroup_metrics


def test_subgroup_metrics_excludes_small_and_single_class_groups():
    rng = np.random.default_rng(0)
    groups = pd.Series(["A"] * 40 + ["B"] * 5 + ["C"] * 40)
    y = pd.Series([0, 1] * 20 + [0, 1, 0, 1, 0] + [1] * 40)
    proba = np.where(y == 1, 0.8, 0.2) + rng.normal(0, 0.05, len(y))
    df = subgroup_metrics(y, proba, groups, threshold=0.5, min_size=30)
    assert list(df["group"]) == ["A"]  # B trop petit, C a une seule classe
    assert int(df.loc[0, "n"]) == 40
    assert "pr_auc" in df.columns and "recall" in df.columns


def test_subgroup_metrics_excludes_groups_with_too_few_positives():
    # ST127-like lineage: plenty of isolates, a single resistant one.
    groups = pd.Series(["big"] * 160 + ["balanced"] * 40)
    y = pd.Series([1] + [0] * 159 + [0, 1] * 20)
    proba = np.where(y == 1, 0.8, 0.2)
    df = subgroup_metrics(y, proba, groups, threshold=0.5, min_size=30)
    assert list(df["group"]) == ["balanced"]
    # Lowering the floor brings it back, with its metrics flagged as thin.
    thin = subgroup_metrics(
        y, proba, groups, threshold=0.5, min_size=30, min_per_class=1
    )
    assert set(thin["group"]) == {"big", "balanced"}
    assert int(thin.loc[thin["group"] == "big", "n_positive"].iloc[0]) == 1


def test_subgroup_metrics_rejects_invalid_proba():
    groups = pd.Series(["A"] * 30)
    y = pd.Series([0, 1] * 15)
    proba = np.full(30, 1.5)
    with pytest.raises(ValueError):
        subgroup_metrics(y, proba, groups, threshold=0.5, min_size=30)


def test_subgroup_metrics_empty_output_has_all_columns():
    y = pd.Series([0, 1] * 15)
    proba = np.full(30, 0.5)
    groups = pd.Series(["A"] * 30)
    df = subgroup_metrics(y, proba, groups, threshold=0.5, min_size=31)
    assert df.empty
    assert list(df.columns) == [
        "group",
        "n",
        "n_positive",
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "roc_auc",
        "pr_auc",
        "brier",
        "threshold",
    ]
