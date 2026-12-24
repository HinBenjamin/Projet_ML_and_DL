from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st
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
    # Lists are searched on the inner split; each still contains the value the
    # notebook used, so the previous setting stays reachable.
    assert cfg.models.lasso["C"] == [0.01, 0.05, 0.2]
    assert cfg.models.pca_lr["n_components"] == [20, 50, 100]
    assert cfg.models.pls_lr["n_components"] == [5, 10, 20]
    assert cfg.models.baseline_tree == {"max_depth": 2}, "the baseline must stay fixed"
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


@pytest.mark.parametrize(
    ("section", "field", "bad_value"),
    [
        ("gate", "min_pr_auc_cv", -0.01),
        ("gate", "max_brier_calibrated_cv", 1.01),
        ("gate", "min_recall_cv", 2.0),
        ("serving", "explain_top_k", 0),
        ("drift", "psi_threshold", 0.0),
        ("drift", "top_n_features", 0),
        ("calibration", "methods", []),
    ],
)
def test_config_rejects_out_of_range_values(section, field, bad_value):
    data = load_config(CONFIG).model_dump()
    data[section][field] = bad_value
    with pytest.raises(ValidationError):
        AppConfig.model_validate(data)


def test_config_rejects_non_positive_n_features():
    data = load_config(CONFIG).model_dump()
    data["n_features"] = 0
    with pytest.raises(ValidationError):
        AppConfig.model_validate(data)


@given(st.floats(min_value=0, max_value=1, allow_nan=False, allow_infinity=False))
def test_gate_thresholds_accept_probabilities(value):
    data = load_config(CONFIG).model_dump()
    data["gate"]["min_pr_auc_cv"] = value
    assert AppConfig.model_validate(data).gate.min_pr_auc_cv == value


@given(
    st.one_of(
        st.floats(max_value=-1e-9, allow_nan=False, allow_infinity=False),
        st.floats(min_value=1 + 1e-9, allow_nan=False, allow_infinity=False),
    )
)
def test_gate_thresholds_reject_non_probabilities(value):
    data = load_config(CONFIG).model_dump()
    data["gate"]["min_recall_cv"] = value
    with pytest.raises(ValidationError):
        AppConfig.model_validate(data)


def test_les_configs_existantes_se_chargent_sans_section_raw():
    # Les deux configurations livrées partent d'un parquet déjà nettoyé : la
    # nouvelle section ne doit pas devenir obligatoire sous elles.
    for nom in ("configs/ciprofloxacin.yaml", "configs/cefotaxime.yaml"):
        assert load_config(nom).raw is None


def test_une_config_avec_raw_expose_les_chemins(tmp_path):
    import yaml

    brut = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    brut["raw"] = {"vcf": "data/raw/variants.vcf.gz", "csv": "data/raw/isolats.csv"}
    chemin = tmp_path / "avec_raw.yaml"
    chemin.write_text(yaml.safe_dump(brut), encoding="utf-8")

    config = load_config(chemin)

    assert config.raw.vcf == Path("data/raw/variants.vcf.gz")
    assert config.raw.csv == Path("data/raw/isolats.csv")
    assert config.raw.min_carriers == 5
    assert config.raw.max_carriers == 0
