from pathlib import Path

import pytest
from pydantic import ValidationError

from amr.config import AppConfig, load_config

CONFIG = Path("configs/ciprofloxacin.yaml")


def test_load_ciprofloxacin_config():
    cfg = load_config(CONFIG)
    assert cfg.dataset == "ciprofloxacin"
    assert cfg.n_features == 20929
    assert cfg.benchmark.n_splits == 5
    assert cfg.benchmark.inner_val_fraction == pytest.approx(0.15)
    assert cfg.benchmark.seeds == [42, 43, 44]
    assert cfg.benchmark.final_seed == 42
    assert cfg.models.lasso["C"] == 0.05
    assert cfg.models.pca_lr["n_components"] == 50
    assert cfg.models.pls_lr["n_components"] == 10
    assert cfg.gate.min_pr_auc_cv == 0.90
    assert cfg.gate.max_brier_calibrated_cv == 0.10
    assert cfg.gate.min_recall_cv == 0.85
    assert cfg.registry.model_name == "ciprofloxacin-resistance"
    assert cfg.registry.experiment_name == "amr-ciprofloxacin"


def test_config_rejects_unknown_key():
    data = load_config(CONFIG).model_dump()
    data["unexpected"] = 1
    with pytest.raises(ValidationError):
        AppConfig.model_validate(data)


def test_config_rejects_bad_split_count():
    data = load_config(CONFIG).model_dump()
    data["benchmark"]["n_splits"] = 1
    with pytest.raises(ValidationError):
        AppConfig.model_validate(data)


def test_config_rejects_bad_inner_fraction():
    data = load_config(CONFIG).model_dump()
    data["benchmark"]["inner_val_fraction"] = 1.2
    with pytest.raises(ValidationError):
        AppConfig.model_validate(data)
