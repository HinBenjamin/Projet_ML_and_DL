import numpy as np
import pandas as pd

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
