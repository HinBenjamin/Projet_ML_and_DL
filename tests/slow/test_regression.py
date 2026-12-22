from __future__ import annotations

from pathlib import Path

import pytest
from sklearn.metrics import average_precision_score

from amr.config import load_config
from amr.data.loader import load_splits
from amr.evaluation.metrics import best_threshold
from amr.models import make_model

CONFIG_PATH = Path("configs/ciprofloxacin.yaml")


@pytest.mark.slow
def test_real_splits_integrity_matches_readme() -> None:
    splits = load_splits(load_config(CONFIG_PATH))
    expected = {
        "train": (splits.train, 4074, 975),
        "val": (splits.val, 932, 156),
        "test": (splits.test, 929, 154),
    }
    for name, (part, rows, positives) in expected.items():
        assert len(part.X) == rows, name
        assert int(part.y.sum()) == positives, name
        assert part.X.shape[1] == 20929, name
        assert (part.X.isna().sum().sum()) == 0, name
    group_sets = {
        name: set(part.groups.astype(str)) for name, (part, _, _) in expected.items()
    }
    assert group_sets["train"].isdisjoint(group_sets["val"])
    assert group_sets["train"].isdisjoint(group_sets["test"])
    assert group_sets["val"].isdisjoint(group_sets["test"])
    prevalences = {
        name: positives / rows for name, (_, rows, positives) in expected.items()
    }
    assert prevalences["train"] == pytest.approx(0.239, abs=0.001)
    assert prevalences["val"] == pytest.approx(0.167, abs=0.001)
    assert prevalences["test"] == pytest.approx(0.166, abs=0.001)


@pytest.mark.slow
def test_xgboost_notebook_path_reproduces_readme_pr_auc() -> None:
    splits = load_splits(load_config(CONFIG_PATH))
    model = make_model("xgboost", {}, seed=42)
    model.fit(splits.train.X, splits.train.y.to_numpy())
    val_proba = model.predict_proba(splits.val.X)[:, 1]
    threshold = best_threshold(splits.val.y.to_numpy(), val_proba)
    test_proba = model.predict_proba(splits.test.X)[:, 1]
    pr_auc = float(average_precision_score(splits.test.y.to_numpy(), test_proba))
    assert 0.5 <= threshold <= 0.99
    assert pr_auc == pytest.approx(0.951, abs=0.01)
